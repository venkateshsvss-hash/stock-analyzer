"""
Data Fetcher Module for Stock Market Analysis.
Retrieves price history, financial statements, valuation metrics, and news.
"""

from typing import Dict, Any, List, Optional, Tuple
import os
import json
import re
import datetime
from datetime import time
from zoneinfo import ZoneInfo
import logging
import difflib
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

CURRENCY_MAP = {
    "USD": "$",
    "INR": "₹",
    "JPY": "¥",
    "EUR": "€",
    "GBP": "£",
    "GBp": "p",
    "CAD": "CA$",
    "AUD": "A$",
    "CHF": "CHF ",
    "HKD": "HK$",
    "SGD": "S$",
    "CNY": "¥",
    "KRW": "₩",
    "BRL": "R$",
    "SEK": "kr",
    "NOK": "kr",
    "DKK": "kr",
    "TWD": "NT$",
}

def get_currency_symbol(currency_code: str = "USD", ticker: str = "") -> str:
    """Return appropriate currency symbol ($ , ₹, ¥, €, £, etc.) for a given currency code or ticker."""
    curr = (currency_code or "").upper().strip()
    if curr in CURRENCY_MAP:
        return CURRENCY_MAP[curr]
    
    # Fallback by ticker suffix
    t = (ticker or "").upper().strip()
    if t.endswith(".NS") or t.endswith(".BO"):
        return "₹"
    elif t.endswith(".T"):
        return "¥"
    elif t.endswith(".L"):
        return "£"
    elif t.endswith(".DE") or t.endswith(".PA") or t.endswith(".AS"):
        return "€"
    elif t.endswith(".TO") or t.endswith(".V"):
        return "CA$"
    elif t.endswith(".AX"):
        return "A$"
    elif t.endswith(".HK"):
        return "HK$"
        
    return "$"

def format_currency(value: float, currency_code: str = "USD", ticker: str = "", decimals: int = 2) -> str:
    """Format numerical value with appropriate currency symbol and decimals."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    sym = get_currency_symbol(currency_code, ticker)
    curr = (currency_code or "").upper().strip()
    if curr in ["JPY", "KRW"]:
        return f"{sym}{value:,.0f}"
    return f"{sym}{value:,.{decimals}f}"

def format_market_cap(mcap: float, currency_code: str = "USD", curr_sym: str = "$") -> str:
    """Format market capitalization with localized abbreviations (Lakh Cr, Trillion, Billions)."""
    if not mcap or (isinstance(mcap, float) and np.isnan(mcap)) or mcap <= 0:
        return "N/A"
    curr = (currency_code or "").upper().strip()
    if curr == "INR":
        if mcap >= 1e12:
            return f"₹{mcap/1e12:.2f} Lakh Cr"
        elif mcap >= 1e7:
            return f"₹{mcap/1e7:,.0f} Cr"
        return f"₹{mcap:,.0f}"
    elif curr == "JPY":
        if mcap >= 1e12:
            return f"¥{mcap/1e12:.1f} Trillion"
        return f"¥{mcap/1e8:,.0f} 億"
    else:
        if mcap >= 1e12:
            return f"{curr_sym}{mcap/1e12:.2f}T"
        elif mcap >= 1e9:
            return f"{curr_sym}{mcap/1e9:.2f}B"
        elif mcap >= 1e6:
            return f"{curr_sym}{mcap/1e6:.2f}M"
        return f"{curr_sym}{mcap:,.0f}"

def get_market_timing(identifier: str) -> Dict[str, Any]:
    """
    Returns live market trading hours, local exchange clock, and open/closed status.
    Accepts market codes ('US', 'IN', 'JP') or stock ticker symbols ('NVDA', 'RELIANCE.NS', '7203.T').
    """
    id_upper = (identifier or "").upper().strip()
    if id_upper in ["IN", "INDIA"] or id_upper.endswith(".NS") or id_upper.endswith(".BO"):
        m_key = "IN"
    elif id_upper in ["JP", "JAPAN"] or id_upper.endswith(".T"):
        m_key = "JP"
    else:
        m_key = "US"

    if m_key == "US":
        tz = ZoneInfo("America/New_York")
        now = datetime.datetime.now(tz)
        weekday = now.weekday()
        current_t = now.time()
        is_weekday = weekday < 5
        is_regular = is_weekday and (time(9, 30) <= current_t < time(16, 0))
        is_extended = is_weekday and ((time(4, 0) <= current_t < time(9, 30)) or (time(16, 0) <= current_t < time(20, 0)))

        if is_regular:
            status = "🟢 OPEN"
            short = "OPEN"
            detail = "Live Regular Trading Active"
            color = "#10B981"
            bg = "#ecfdf5"
        elif is_extended:
            status = "🟡 EXTENDED"
            short = "EXTENDED"
            detail = "Pre-Market / After-Hours Session"
            color = "#D97706"
            bg = "#fffbeb"
        else:
            status = "🔴 CLOSED"
            short = "CLOSED"
            detail = "Market Closed (Opens Mon–Fri 9:30 AM ET)"
            color = "#EF4444"
            bg = "#fef2f2"

        return {
            "market_code": "US",
            "country_flag": "🇺🇸",
            "market_name": "US (NYSE / NASDAQ)",
            "currency_label": "$ USD",
            "trading_hours": "9:30 AM – 4:00 PM ET",
            "timezone_abbr": now.strftime("%Z"),
            "local_time": now.strftime("%I:%M %p %Z"),
            "status": status,
            "status_short": short,
            "status_detail": detail,
            "is_open": is_regular,
            "color": color,
            "bg": bg,
        }

    elif m_key == "IN":
        tz = ZoneInfo("Asia/Kolkata")
        now = datetime.datetime.now(tz)
        weekday = now.weekday()
        current_t = now.time()
        is_weekday = weekday < 5
        is_regular = is_weekday and (time(9, 15) <= current_t < time(15, 30))
        is_preopen = is_weekday and (time(9, 0) <= current_t < time(9, 15))

        if is_regular:
            status = "🟢 OPEN"
            short = "OPEN"
            detail = "Live Regular Trading Active (NSE/BSE)"
            color = "#10B981"
            bg = "#ecfdf5"
        elif is_preopen:
            status = "🟡 PRE-OPEN"
            short = "PRE-OPEN"
            detail = "Pre-Market Discovery Order Session"
            color = "#D97706"
            bg = "#fffbeb"
        else:
            status = "🔴 CLOSED"
            short = "CLOSED"
            detail = "Market Closed (Regular: 9:15 AM – 3:30 PM IST)"
            color = "#EF4444"
            bg = "#fef2f2"

        return {
            "market_code": "IN",
            "country_flag": "🇮🇳",
            "market_name": "India (NSE / BSE)",
            "currency_label": "₹ INR",
            "trading_hours": "9:15 AM – 3:30 PM IST",
            "timezone_abbr": now.strftime("%Z"),
            "local_time": now.strftime("%I:%M %p %Z"),
            "status": status,
            "status_short": short,
            "status_detail": detail,
            "is_open": is_regular,
            "color": color,
            "bg": bg,
        }

    else:  # JP
        tz = ZoneInfo("Asia/Tokyo")
        now = datetime.datetime.now(tz)
        weekday = now.weekday()
        current_t = now.time()
        is_weekday = weekday < 5
        is_open = is_weekday and ((time(9, 0) <= current_t < time(11, 30)) or (time(12, 30) <= current_t < time(15, 30)))
        is_lunch = is_weekday and (time(11, 30) <= current_t < time(12, 30))

        JP_HOLIDAYS = {
            (1, 1): "New Year's Day",
            (1, 2): "Bank Holiday",
            (1, 3): "Bank Holiday",
            (2, 11): "National Foundation Day",
            (2, 23): "Emperor's Birthday",
            (4, 29): "Showa Day",
            (5, 3): "Constitution Memorial Day",
            (5, 4): "Greenery Day",
            (5, 5): "Children's Day",
            (8, 11): "Mountain Day",
            (11, 3): "Culture Day (文化の日)",
            (11, 23): "Labor Thanksgiving Day",
        }
        is_holiday = (now.month, now.day) in JP_HOLIDAYS
        holiday_name = JP_HOLIDAYS.get((now.month, now.day), "")

        if is_holiday:
            status = "🔴 CLOSED (Holiday)"
            short = "HOLIDAY"
            detail = f"TSE Closed for {holiday_name}"
            color = "#EF4444"
            bg = "#fef2f2"
            is_open = False
        elif is_open:
            status = "🟢 OPEN"
            short = "OPEN"
            detail = "Live Regular Trading Active (TSE)"
            color = "#10B981"
            bg = "#ecfdf5"
        elif is_lunch:
            status = "🟡 LUNCH BREAK"
            short = "LUNCH"
            detail = "Midday Intermission (11:30 AM – 12:30 PM JST)"
            color = "#D97706"
            bg = "#fffbeb"
        else:
            status = "🔴 CLOSED"
            short = "CLOSED"
            detail = "Market Closed (Regular: 9:00 AM – 3:30 PM JST)"
            color = "#EF4444"
            bg = "#fef2f2"

        return {
            "market_code": "JP",
            "country_flag": "🇯🇵",
            "market_name": "Japan (Tokyo Stock Exchange)",
            "currency_label": "¥ JPY",
            "trading_hours": "9:00 AM – 3:30 PM JST",
            "timezone_abbr": now.strftime("%Z"),
            "local_time": now.strftime("%I:%M %p %Z"),
            "status": status,
            "status_short": short,
            "status_detail": detail,
            "is_open": is_open,
            "color": color,
            "bg": bg,
        }

class StockDataFetcher:
    """Fetches real-time and historical stock data, financials, and news using yfinance."""

    def __init__(self, ticker: str):
        self.ticker_symbol = resolve_canonical_symbol(ticker).strip().upper()
        self._ticker_obj = None

    @property
    def ticker(self):
        if self._ticker_obj is None:
            import yfinance as yf
            self._ticker_obj = yf.Ticker(self.ticker_symbol)
        return self._ticker_obj

    def _fetch_live_chart_quote(self) -> Dict[str, Any]:
        """Fetch real-time exchange quote and 5-day OHLC metadata directly from Yahoo v8 Chart API."""
        import requests
        headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
        encoded_sym = requests.utils.quote(self.ticker_symbol, safe="")
        for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
            try:
                url = f"https://{host}/v8/finance/chart/{encoded_sym}?range=5d&interval=1d"
                resp = requests.get(url, headers=headers, timeout=4)
                if resp.status_code != 200:
                    continue
                result_list = resp.json().get("chart", {}).get("result") or []
                if not result_list:
                    continue
                res_obj = result_list[0]
                meta = res_obj.get("meta") or {}
                closes = res_obj.get("indicators", {}).get("quote", [{}])[0].get("close") or []
                valid_closes = [float(c) for c in closes if c is not None]
                reg_price = float(meta.get("regularMarketPrice") or 0.0)
                if reg_price <= 0 and valid_closes:
                    reg_price = valid_closes[-1]
                prev_c = float(meta.get("previousClose") or meta.get("regularMarketPreviousClose") or 0.0)
                if prev_c <= 0:
                    prev_c = valid_closes[-2] if len(valid_closes) >= 2 else float(meta.get("chartPreviousClose") or reg_price)
                return {
                    "regularMarketPrice": reg_price,
                    "prevClose": prev_c,
                    "dayHigh": float(meta.get("regularMarketDayHigh") or reg_price),
                    "dayLow": float(meta.get("regularMarketDayLow") or reg_price),
                    "fiftyTwoWeekHigh": float(meta.get("fiftyTwoWeekHigh") or 0.0),
                    "fiftyTwoWeekLow": float(meta.get("fiftyTwoWeekLow") or 0.0),
                    "currency": meta.get("currency"),
                    "exchangeName": meta.get("fullExchangeName") or meta.get("exchangeName"),
                    "shortName": meta.get("shortName"),
                    "longName": meta.get("longName"),
                }
            except Exception as e:
                logger.debug(f"Live chart quote fallback failed on {host} for {self.ticker_symbol}: {e}")
        return {}

    def get_info(self) -> Dict[str, Any]:
        """Fetch general company profile and live market quote with multi-source verification."""
        import concurrent.futures

        def _get_yf_info() -> Dict[str, Any]:
            try:
                return self.ticker.info or {}
            except Exception as e:
                logger.warning(f"Error fetching info for {self.ticker_symbol}: {e}")
                return {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fut_info = ex.submit(_get_yf_info)
            fut_chart = ex.submit(self._fetch_live_chart_quote)
            raw_info = fut_info.result()
            chart_q = fut_chart.result()

        # Authoritative current market price: live v8 regularMarketPrice > info currentPrice > fast_info > prevClose
        chart_price = float(chart_q.get("regularMarketPrice") or 0.0)
        info_price = float(raw_info.get("currentPrice") or raw_info.get("regularMarketPrice") or 0.0)
        current_price = chart_price if chart_price > 0 else info_price

        if current_price <= 0:
            try:
                fi = self.ticker.fast_info
                current_price = float(getattr(fi, "last_price", 0.0) or getattr(fi, "regular_market_price", 0.0) or 0.0)
            except Exception:
                pass
        if current_price <= 0:
            current_price = float(raw_info.get("previousClose") or chart_q.get("prevClose") or 0.0)

        prev_close = float(
            raw_info.get("previousClose")
            or raw_info.get("regularMarketPreviousClose")
            or chart_q.get("prevClose")
            or current_price
        )
        change_val = current_price - prev_close if prev_close else 0.0
        change_pct = (change_val / prev_close * 100) if prev_close else 0.0

        day_high = float(chart_q.get("dayHigh") or raw_info.get("dayHigh") or raw_info.get("regularMarketDayHigh") or current_price)
        day_low = float(chart_q.get("dayLow") or raw_info.get("dayLow") or raw_info.get("regularMarketDayLow") or current_price)
        w52_high = float(raw_info.get("fiftyTwoWeekHigh") or chart_q.get("fiftyTwoWeekHigh") or current_price)
        w52_low = float(raw_info.get("fiftyTwoWeekLow") or chart_q.get("fiftyTwoWeekLow") or current_price)
        pct_from_52w = ((current_price - w52_high) / w52_high * 100.0) if w52_high > 0 else 0.0

        # Determine Currency and Symbol
        curr_code = raw_info.get("currency") or chart_q.get("currency")
        if not curr_code:
            if self.ticker_symbol.endswith(".NS") or self.ticker_symbol.endswith(".BO"):
                curr_code = "INR"
            elif self.ticker_symbol.endswith(".T"):
                curr_code = "JPY"
            elif self.ticker_symbol.endswith(".L"):
                curr_code = "GBP"
            elif self.ticker_symbol.endswith(".DE") or self.ticker_symbol.endswith(".PA"):
                curr_code = "EUR"
            else:
                curr_code = "USD"
        curr_code = str(curr_code).upper().strip()
        curr_sym = get_currency_symbol(curr_code, self.ticker_symbol)

        trail_eps = raw_info.get("trailingEps")
        fwd_eps = raw_info.get("forwardEps")
        trailing_pe = raw_info.get("trailingPE")
        if not trailing_pe and trail_eps and float(trail_eps) > 0 and current_price > 0:
            trailing_pe = round(current_price / float(trail_eps), 2)

        book_val = raw_info.get("bookValue")
        price_to_book = raw_info.get("priceToBook")
        try:
            if book_val is not None and float(book_val) > 0 and current_price > 0:
                price_to_book = round(current_price / float(book_val), 2)
            elif price_to_book is not None:
                price_to_book = round(float(price_to_book), 2)
        except (TypeError, ValueError):
            pass

        raw_exchange = raw_info.get("exchange") or chart_q.get("exchangeName") or "N/A"
        if self.ticker_symbol.endswith(".NS") or raw_exchange == "NSI":
            clean_exchange = "NSE"
        elif self.ticker_symbol.endswith(".BO") or raw_exchange == "BOM":
            clean_exchange = "BSE"
        else:
            clean_exchange = raw_exchange

        info = {
            "symbol": self.ticker_symbol,
            "shortName": raw_info.get("shortName") or chart_q.get("shortName") or raw_info.get("longName") or self.ticker_symbol,
            "longName": raw_info.get("longName") or chart_q.get("longName") or raw_info.get("shortName") or chart_q.get("shortName") or self.ticker_symbol,
            "sector": raw_info.get("sector", "N/A"),
            "industry": raw_info.get("industry", "N/A"),
            "country": raw_info.get("country", "N/A"),
            "currency": curr_code,
            "currencySymbol": curr_sym,
            "exchange": clean_exchange,
            "currentPrice": float(current_price),
            "regularMarketPrice": float(current_price),
            "previousClose": float(prev_close),
            "priceChange": float(change_val),
            "priceChangePercent": float(change_pct),
            "dayHigh": float(day_high),
            "dayLow": float(day_low),
            "marketCap": raw_info.get("marketCap", 0),
            "fiftyTwoWeekHigh": w52_high,
            "fiftyTwoWeekLow": w52_low,
            "fiftyTwoWeekHighChangePercent": round(pct_from_52w, 2),
            "beta": raw_info.get("beta", 1.0),
            "trailingPE": trailing_pe,
            "forwardPE": raw_info.get("forwardPE"),
            "trailingEps": trail_eps,
            "forwardEps": fwd_eps,
            "pegRatio": raw_info.get("pegRatio"),
            "bookValue": round(float(book_val), 2) if book_val is not None else None,
            "priceToBook": price_to_book,
            "enterpriseToEbitda": raw_info.get("enterpriseToEbitda"),
            "profitMargins": raw_info.get("profitMargins"),
            "operatingMargins": raw_info.get("operatingMargins"),
            "grossMargins": raw_info.get("grossMargins"),
            "returnOnEquity": raw_info.get("returnOnEquity"),
            "returnOnAssets": raw_info.get("returnOnAssets"),
            "debtToEquity": raw_info.get("debtToEquity"),
            "currentRatio": raw_info.get("currentRatio"),
            "quickRatio": raw_info.get("quickRatio"),
            "totalRevenue": raw_info.get("totalRevenue"),
            "revenueGrowth": raw_info.get("revenueGrowth"),
            "earningsGrowth": raw_info.get("earningsGrowth"),
            "freeCashflow": raw_info.get("freeCashflow"),
            "dividendYield": raw_info.get("dividendYield"),
            "dividendRate": raw_info.get("dividendRate"),
            "trailingAnnualDividendYield": raw_info.get("trailingAnnualDividendYield"),
            "trailingAnnualDividendRate": raw_info.get("trailingAnnualDividendRate"),
            "fiveYearAvgDividendYield": raw_info.get("fiveYearAvgDividendYield"),
            "payoutRatio": raw_info.get("payoutRatio"),
            "exDividendDate": raw_info.get("exDividendDate"),
            "lastDividendValue": raw_info.get("lastDividendValue"),
            "lastDividendDate": raw_info.get("lastDividendDate"),
            "targetMeanPrice": raw_info.get("targetMeanPrice"),
            "targetHighPrice": raw_info.get("targetHighPrice"),
            "targetLowPrice": raw_info.get("targetLowPrice"),
            "recommendationKey": raw_info.get("recommendationKey", "none"),
            "numberOfAnalystOpinions": raw_info.get("numberOfAnalystOpinions", 0),
            "businessSummary": raw_info.get("longBusinessSummary", "No company description available."),
            "website": raw_info.get("website", ""),
        }
        return info

    def get_price_history(self, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
        """Fetch historical OHLCV price series with direct Yahoo Chart v8 fallback."""
        try:
            df = self.ticker.history(period=period, interval=interval)
            if df is None or df.empty:
                # Fallback to direct Yahoo v8 chart API if yfinance history returned empty
                import requests
                headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
                encoded_sym = requests.utils.quote(self.ticker_symbol, safe="")
                url = f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded_sym}?range={period}&interval={interval}"
                resp = requests.get(url, headers=headers, timeout=5)
                if resp.status_code == 200:
                    res_list = resp.json().get("chart", {}).get("result") or []
                    if res_list:
                        r0 = res_list[0]
                        ts = r0.get("timestamp") or []
                        q = (r0.get("indicators", {}).get("quote") or [{}])[0]
                        if ts and q:
                            df = pd.DataFrame({
                                "Open": q.get("open", []),
                                "High": q.get("high", []),
                                "Low": q.get("low", []),
                                "Close": q.get("close", []),
                                "Volume": q.get("volume", []),
                            }, index=pd.to_datetime(ts, unit="s"))

            if df is None or df.empty:
                logger.warning(f"No price history returned for {self.ticker_symbol}")
                return pd.DataFrame()

            # Flatten MultiIndex columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0] for col in df.columns]

            # Ensure expected columns
            expected_cols = ["Open", "High", "Low", "Close", "Volume"]
            for col in expected_cols:
                if col not in df.columns:
                    df[col] = np.nan

            df = df.dropna(subset=["Close"])
            # Reset index or clean timestamp
            df.index = pd.to_datetime(df.index)
            return df
        except Exception as e:
            logger.error(f"Error fetching price history for {self.ticker_symbol}: {e}")
            return pd.DataFrame()

    def get_financial_statements(self) -> Dict[str, pd.DataFrame]:
        """Fetch Income Statement, Balance Sheet, and Cash Flow."""
        financials = {
            "income_statement": pd.DataFrame(),
            "balance_sheet": pd.DataFrame(),
            "cash_flow": pd.DataFrame(),
            "quarterly_income_statement": pd.DataFrame(),
            "quarterly_balance_sheet": pd.DataFrame(),
            "quarterly_cash_flow": pd.DataFrame(),
        }

        try:
            # Annual statements
            if hasattr(self.ticker, "income_stmt") and self.ticker.income_stmt is not None and not self.ticker.income_stmt.empty:
                financials["income_statement"] = self.ticker.income_stmt
            elif hasattr(self.ticker, "financials") and self.ticker.financials is not None:
                financials["income_statement"] = self.ticker.financials

            if hasattr(self.ticker, "balance_sheet") and self.ticker.balance_sheet is not None:
                financials["balance_sheet"] = self.ticker.balance_sheet

            if hasattr(self.ticker, "cashflow") and self.ticker.cashflow is not None:
                financials["cash_flow"] = self.ticker.cashflow

            # Quarterly statements
            if hasattr(self.ticker, "quarterly_income_stmt") and self.ticker.quarterly_income_stmt is not None:
                financials["quarterly_income_statement"] = self.ticker.quarterly_income_stmt
            if hasattr(self.ticker, "quarterly_balance_sheet") and self.ticker.quarterly_balance_sheet is not None:
                financials["quarterly_balance_sheet"] = self.ticker.quarterly_balance_sheet
            if hasattr(self.ticker, "quarterly_cashflow") and self.ticker.quarterly_cashflow is not None:
                financials["quarterly_cash_flow"] = self.ticker.quarterly_cashflow

        except Exception as e:
            logger.error(f"Error fetching financial statements: {e}")

        # Clean column formats (dates as YYYY-MM-DD strings)
        for key, df in financials.items():
            if not df.empty:
                try:
                    df.columns = [
                        col.strftime("%Y-%m-%d") if hasattr(col, "strftime") else str(col)[:10]
                        for col in df.columns
                    ]
                except Exception:
                    pass
                financials[key] = df

        return financials

    def get_recent_news(self) -> List[Dict[str, Any]]:
        """Fetch latest news articles related to the company using yfinance Search and RSS fallback."""
        news_items = []
        seen_titles = set()

        # Tier 1: yfinance Search (returns rich, live articles for major stocks)
        try:
            import yfinance as yf
            search_obj = yf.Search(self.ticker_symbol, news_count=10)
            raw_search_news = getattr(search_obj, "news", []) or []
            for item in raw_search_news:
                title = (item.get("title") or "").strip()
                if not title:
                    content = item.get("content", {})
                    if isinstance(content, dict):
                        title = (content.get("title") or "").strip()

                if title and title not in seen_titles:
                    seen_titles.add(title)
                    pub_time = item.get("providerPublishTime")
                    if pub_time:
                        try:
                            d_str = datetime.datetime.fromtimestamp(pub_time).strftime("%a, %d %b %Y")
                        except Exception:
                            d_str = str(pub_time)
                    else:
                        d_str = "Recent"

                    news_items.append({
                        "title": title,
                        "publisher": item.get("publisher") or "Financial Media",
                        "link": item.get("link") or "#",
                        "date": d_str,
                        "timestamp": int(pub_time) if pub_time else 0
                    })
        except Exception as e:
            logger.warning(f"Error fetching search news for {self.ticker_symbol}: {e}")

        # Tier 2: Legacy ticker.news
        if len(news_items) < 4:
            try:
                raw_news = self.ticker.news or []
                for item in raw_news:
                    title = (item.get("title") or "").strip()
                    if not title:
                        content = item.get("content", {})
                        if isinstance(content, dict):
                            title = (content.get("title") or "").strip()

                    if title and title not in seen_titles:
                        seen_titles.add(title)
                        pub_time = item.get("providerPublishTime")
                        d_str = datetime.datetime.fromtimestamp(pub_time).strftime("%a, %d %b %Y") if pub_time else "Recent"
                        news_items.append({
                            "title": title,
                            "publisher": item.get("publisher") or "Market News",
                            "link": item.get("link") or "#",
                            "date": d_str,
                            "timestamp": int(pub_time) if pub_time else 0
                        })
            except Exception as e:
                logger.warning(f"Error fetching ticker.news: {e}")

        # Tier 3: Financial Google News RSS (Guarantees fresh articles for any global ticker)
        if len(news_items) < 4:
            try:
                import requests
                import xml.etree.ElementTree as ET
                import email.utils
                query = self.ticker_symbol.replace(".NS", "").replace(".BO", "")
                rss_url = f"https://news.google.com/rss/search?q={query}+stock+market+news&hl=en-US&gl=US&ceid=US:en"
                resp = requests.get(rss_url, timeout=5)
                if resp.status_code == 200:
                    root = ET.fromstring(resp.content)
                    for item in root.findall(".//item")[:10]:
                        title_el = item.find("title")
                        link_el = item.find("link")
                        pub_date_el = item.find("pubDate")
                        source_el = item.find("source")

                        if title_el is not None and title_el.text:
                            raw_t = title_el.text.strip()
                            pub_name = source_el.text.strip() if source_el is not None and source_el.text else "Financial News"
                            if " - " in raw_t:
                                parts = raw_t.rsplit(" - ", 1)
                                raw_t = parts[0]
                                if pub_name == "Financial News":
                                    pub_name = parts[1]

                            if raw_t and raw_t not in seen_titles:
                                seen_titles.add(raw_t)
                                ts = 0
                                d_str = "Recent"
                                if pub_date_el is not None and pub_date_el.text:
                                    raw_date_str = pub_date_el.text.strip()
                                    try:
                                        dt = email.utils.parsedate_to_datetime(raw_date_str)
                                        ts = int(dt.timestamp())
                                        d_str = dt.strftime("%a, %d %b %Y")
                                    except Exception:
                                        d_str = raw_date_str[:16]

                                news_items.append({
                                    "title": raw_t,
                                    "publisher": pub_name,
                                    "link": link_el.text if link_el is not None else "#",
                                    "date": d_str,
                                    "timestamp": ts
                                })
            except Exception as e:
                logger.warning(f"Error fetching RSS fallback news: {e}")

        # Sort so newest/freshest articles always appear first
        news_items.sort(key=lambda x: x.get("timestamp") or 0, reverse=True)
        return news_items

    def _fetch_nse_dividend_history(self, base_symbol: str) -> pd.Series:
        """Fallback: fetch cash dividend & REIT/InvIT distribution history from NSE Corporate Actions."""
        try:
            import requests
            headers = {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
                "Accept": "application/json, text/plain, */*",
            }
            url = f"https://www.nseindia.com/api/corporates-corporateActions?index=equities&symbol={base_symbol}"
            resp = requests.get(url, headers=headers, timeout=4)
            if resp.status_code != 200:
                return pd.Series(dtype=float)

            rows = resp.json()
            if not isinstance(rows, list):
                return pd.Series(dtype=float)

            records: Dict[pd.Timestamp, float] = {}
            for item in rows:
                subj = str(item.get("subject") or "").strip()
                ex_dt_str = str(item.get("exDate") or "").strip()
                if not subj or not ex_dt_str or ex_dt_str == "-":
                    continue
                upper_subj = subj.upper()
                if "DIVIDEND" not in upper_subj and "DISTRIBUTION" not in upper_subj:
                    continue
                # Extract leading per-share/per-unit amount: e.g. "Dividend - Rs 4 Per Share" or "Distribution - Rs 7.07 Per Unit..."
                m = re.search(r'(?:RS\.?|RE\.?|INR)\s*([0-9]+(?:\.[0-9]+)?)', subj, re.IGNORECASE)
                if not m:
                    continue
                amt = float(m.group(1))
                if amt <= 0:
                    continue
                try:
                    dt = pd.to_datetime(ex_dt_str, format="%d-%b-%Y")
                except Exception:
                    continue
                records[dt] = records.get(dt, 0.0) + amt

            if records:
                ser = pd.Series(records).sort_index()
                return ser
        except Exception as e:
            logger.debug(f"NSE dividend fallback failed for {base_symbol}: {e}")
        return pd.Series(dtype=float)

    def get_dividend_data(self) -> Dict[str, Any]:
        """Fetch historical and current dividend details (TTM yield, annual rate, payout ratio, ex-date, history)."""
        res = {
            "has_dividends": False,
            "dividend_rate": 0.0,
            "dividend_yield": 0.0,
            "ttm_dividend": 0.0,
            "payout_ratio": 0.0,
            "ex_dividend_date": "N/A",
            "yearly_history": pd.DataFrame(),
            "recent_payouts": pd.DataFrame(),
            "status_text": "Non-Dividend Payer",
            "summary": "This stock does not currently pay cash dividends. Earnings are retained for growth & reinvestment."
        }

        try:
            info = self.get_info()
            curr_price = float(info.get("currentPrice") or 0.0)
            if curr_price <= 0:
                p_df = self.get_price_history(period="5d")
                if not p_df.empty:
                    curr_price = float(p_df["Close"].iloc[-1])

            raw_div_rate = float(info.get("dividendRate") or 0.0)
            trail_div_rate = float(info.get("trailingAnnualDividendRate") or 0.0)
            raw_div_yield = float(info.get("dividendYield") or 0.0)
            trail_div_yield_pct = float(info.get("trailingAnnualDividendYield") or 0.0) * 100.0

            # Only rescale raw_div_yield if it was clearly supplied as a decimal fraction (e.g. 0.04 vs expected 4.0%),
            # without corrupting legitimate < 0.10% dividend yields (like ADANIENT 0.05%, DIXON 0.08%).
            if raw_div_yield > 0 and curr_price > 0 and raw_div_rate > 0:
                expected_y = (raw_div_rate / curr_price) * 100.0
                if expected_y >= 0.5 and raw_div_yield < (expected_y / 20.0):
                    raw_div_yield = raw_div_yield * 100.0

            payout_ratio = float(info.get("payoutRatio") or 0.0)
            if 0 < payout_ratio <= 5.0:
                payout_ratio = payout_ratio * 100.0

            raw_ex = info.get("exDividendDate") or info.get("lastDividendDate")
            ex_date_str = "N/A"
            if raw_ex:
                try:
                    ex_date_str = datetime.datetime.fromtimestamp(int(raw_ex)).strftime("%Y-%m-%d")
                except Exception:
                    ex_date_str = str(raw_ex)[:10]

            divs = getattr(self.ticker, "dividends", pd.Series(dtype=float))
            if (divs is None or divs.empty) and (self.ticker_symbol.endswith(".NS") or self.ticker_symbol.endswith(".BO")):
                divs = self._fetch_nse_dividend_history(self.ticker_symbol.split(".")[0])

            if divs is not None and not divs.empty:
                divs = divs[divs > 0].copy()
                if not divs.empty:
                    idx = pd.to_datetime(divs.index)
                    if getattr(idx, "tz", None) is not None:
                        idx = idx.tz_localize(None)
                    divs.index = idx
                    divs = divs.sort_index()

                    # Use actual NSE exDate if exDividendDate wasn't populated
                    if ex_date_str == "N/A":
                        ex_date_str = divs.index[-1].strftime("%Y-%m-%d")

                    # Trailing 12-Month (TTM) cash dividend per share
                    cutoff_366 = pd.Timestamp.now() - pd.DateOffset(days=366)
                    ttm_divs = divs[divs.index >= cutoff_366]
                    ttm_total = float(ttm_divs.sum()) if not ttm_divs.empty else 0.0

                    # Check recency of latest dividend (18 months threshold for annual payers)
                    cutoff_550 = pd.Timestamp.now() - pd.DateOffset(days=550)
                    latest_div_dt = divs.index[-1]
                    is_recently_active = (latest_div_dt >= cutoff_550) or (raw_div_rate > 0) or (raw_div_yield > 0)

                    # Group by year: total dividend paid per share and count of payouts
                    yearly_s = divs.groupby(divs.index.year).agg(["sum", "count"])
                    yearly = yearly_s.reset_index()
                    yearly.columns = ["Year", "total_dividend", "payout_count"]
                    yearly["total_dividend"] = yearly["total_dividend"].round(3)
                    yearly = yearly.sort_values("Year", ascending=False)

                    # Recent quarterly / interim payouts (last 16 records)
                    recent_df = divs.reset_index()
                    recent_df.columns = ["Date", "Amount"]
                    recent_df["Date"] = pd.to_datetime(recent_df["Date"]).dt.strftime("%Y-%m-%d")
                    recent_df["Amount"] = recent_df["Amount"].round(3)
                    recent_df = recent_df.sort_values("Date", ascending=False).head(16)

                    curr_year = datetime.datetime.now().year
                    recent_year_div = yearly[yearly["Year"] == curr_year - 1]["total_dividend"].values
                    last_year_total = float(recent_year_div[0]) if len(recent_year_div) > 0 else (
                        float(yearly.iloc[0]["total_dividend"]) if not yearly.empty else raw_div_rate
                    )

                    payout_freq = int(yearly.iloc[0]["payout_count"]) if not yearly.empty else 1
                    freq_name = "Quarterly" if payout_freq >= 4 else ("Semi-Annual" if payout_freq == 2 else "Annual")

                    # Authoritative annual dividend rate (TTM actuals preferred over stale annualization)
                    if ttm_total > 0:
                        eff_rate = ttm_total
                    elif trail_div_rate > 0:
                        eff_rate = trail_div_rate
                    elif raw_div_rate > 0:
                        eff_rate = raw_div_rate
                    elif is_recently_active:
                        eff_rate = last_year_total
                    else:
                        eff_rate = 0.0

                    # Authoritative Dividend Yield:
                    # 1. TTM cash dividend / live current price (matches Zerodha / Screener / Tickertape)
                    # 2. trailingAnnualDividendYield from Yahoo
                    # 3. dividendYield from Yahoo
                    # 4. eff_rate / curr_price
                    if ttm_total > 0 and curr_price > 0:
                        eff_yield = (ttm_total / curr_price) * 100.0
                    elif trail_div_yield_pct > 0:
                        eff_yield = trail_div_yield_pct
                    elif raw_div_yield > 0:
                        eff_yield = raw_div_yield
                    elif eff_rate > 0 and curr_price > 0:
                        eff_yield = (eff_rate / curr_price) * 100.0
                    else:
                        eff_yield = 0.0

                    curr_sym = info.get("currencySymbol", "$")
                    if is_recently_active:
                        res = {
                            "has_dividends": True,
                            "dividend_rate": round(eff_rate, 2),
                            "dividend_yield": round(eff_yield, 2),
                            "ttm_dividend": round(ttm_total if ttm_total > 0 else eff_rate, 2),
                            "payout_ratio": round(payout_ratio, 2),
                            "ex_dividend_date": ex_date_str,
                            "frequency": freq_name,
                            "yearly_history": yearly,
                            "recent_payouts": recent_df,
                            "status_text": "Active Dividend Payer",
                            "summary": f"Consistent dividend payer ({freq_name} distributions). Trailing 12M dividend is {curr_sym}{eff_rate:.2f}/share (Yield: {eff_yield:.2f}%)."
                        }
                    else:
                        res = {
                            "has_dividends": False,
                            "dividend_rate": 0.0,
                            "dividend_yield": 0.0,
                            "ttm_dividend": 0.0,
                            "payout_ratio": 0.0,
                            "ex_dividend_date": ex_date_str,
                            "frequency": freq_name,
                            "yearly_history": yearly,
                            "recent_payouts": recent_df,
                            "status_text": f"Inactive Dividend Payer (Last paid {latest_div_dt.year})",
                            "summary": f"No recent dividends in the past 18 months (last distribution was in {latest_div_dt.strftime('%Y-%m-%d')})."
                        }
                    return res

            # Fallback when historical ticker.dividends series is empty, but Yahoo info reports active dividend yield/rate
            eff_rate = trail_div_rate or raw_div_rate
            if raw_div_yield > 0 or trail_div_yield_pct > 0 or eff_rate > 0:
                if eff_rate > 0 and curr_price > 0:
                    eff_yield = (eff_rate / curr_price) * 100.0
                else:
                    eff_yield = trail_div_yield_pct or raw_div_yield
                if eff_rate == 0 and eff_yield > 0 and curr_price > 0:
                    eff_rate = (eff_yield / 100.0) * curr_price
                curr_sym = info.get("currencySymbol", "$")
                res = {
                    "has_dividends": True,
                    "dividend_rate": round(eff_rate, 2),
                    "dividend_yield": round(eff_yield, 2),
                    "ttm_dividend": round(eff_rate, 2),
                    "payout_ratio": round(payout_ratio, 2),
                    "ex_dividend_date": ex_date_str,
                    "frequency": "Annual",
                    "yearly_history": pd.DataFrame(),
                    "recent_payouts": pd.DataFrame(),
                    "status_text": "Active Dividend Payer",
                    "summary": f"Active dividend payer. Annualized dividend is {curr_sym}{eff_rate:.2f}/share (Yield: {eff_yield:.2f}%)."
                }
        except Exception as e:
            logger.error(f"Error fetching dividend data for {self.ticker_symbol}: {e}")

        return res


COMMON_COMPANIES = {
    # --- US MEGA-CAP TECH & GROWTH ($ USD) ---
    "APPLE": [("AAPL", "Apple Inc.", "NASDAQ")],
    "AAPL": [("AAPL", "Apple Inc.", "NASDAQ")],
    "TESLA": [("TSLA", "Tesla, Inc.", "NASDAQ")],
    "TSLA": [("TSLA", "Tesla, Inc.", "NASDAQ")],
    "NVIDIA": [("NVDA", "NVIDIA Corporation", "NASDAQ")],
    "NVDA": [("NVDA", "NVIDIA Corporation", "NASDAQ")],
    "MICROSOFT": [("MSFT", "Microsoft Corporation", "NASDAQ")],
    "MSFT": [("MSFT", "Microsoft Corporation", "NASDAQ")],
    "AMAZON": [("AMZN", "Amazon.com, Inc.", "NASDAQ")],
    "AMZN": [("AMZN", "Amazon.com, Inc.", "NASDAQ")],
    "GOOGLE": [("GOOGL", "Alphabet Inc.", "NASDAQ")],
    "GOOGL": [("GOOGL", "Alphabet Inc.", "NASDAQ")],
    "GOOG": [("GOOG", "Alphabet Inc.", "NASDAQ")],
    "ALPHABET": [("GOOGL", "Alphabet Inc.", "NASDAQ")],
    "META": [("META", "Meta Platforms, Inc.", "NASDAQ")],
    "FACEBOOK": [("META", "Meta Platforms, Inc.", "NASDAQ")],
    "NETFLIX": [("NFLX", "Netflix, Inc.", "NASDAQ")],
    "NFLX": [("NFLX", "Netflix, Inc.", "NASDAQ")],
    "AMD": [("AMD", "Advanced Micro Devices, Inc.", "NASDAQ")],
    "INTEL": [("INTC", "Intel Corporation", "NASDAQ")],
    "INTC": [("INTC", "Intel Corporation", "NASDAQ")],
    "BROADCOM": [("AVGO", "Broadcom Inc.", "NASDAQ")],
    "AVGO": [("AVGO", "Broadcom Inc.", "NASDAQ")],
    "QUALCOMM": [("QCOM", "QUALCOMM Incorporated", "NASDAQ")],
    "QCOM": [("QCOM", "QUALCOMM Incorporated", "NASDAQ")],
    "PALANTIR": [("PLTR", "Palantir Technologies Inc.", "NYSE")],
    "PLTR": [("PLTR", "Palantir Technologies Inc.", "NYSE")],
    "ORACLE": [("ORCL", "Oracle Corporation", "NYSE")],
    "ORCL": [("ORCL", "Oracle Corporation", "NYSE")],
    "SALESFORCE": [("CRM", "Salesforce, Inc.", "NYSE")],
    "CRM": [("CRM", "Salesforce, Inc.", "NYSE")],
    "ADOBE": [("ADBE", "Adobe Inc.", "NASDAQ")],
    "ADBE": [("ADBE", "Adobe Inc.", "NASDAQ")],
    "CISCO": [("CSCO", "Cisco Systems, Inc.", "NASDAQ")],
    "CSCO": [("CSCO", "Cisco Systems, Inc.", "NASDAQ")],
    "IBM": [("IBM", "International Business Machines Corp.", "NYSE")],
    "UBER": [("UBER", "Uber Technologies, Inc.", "NYSE")],
    "COINBASE": [("COIN", "Coinbase Global, Inc.", "NASDAQ")],
    "COIN": [("COIN", "Coinbase Global, Inc.", "NASDAQ")],
    "ALIBABA": [("BABA", "Alibaba Group Holding Limited", "NYSE")],
    "BABA": [("BABA", "Alibaba Group Holding Limited", "NYSE")],

    # --- US BLUE CHIPS & DIVIDEND GIANTS ($ USD) ---
    "BERKSHIRE": [("BRK-B", "Berkshire Hathaway Inc.", "NYSE")],
    "JPMORGAN": [("JPM", "JPMorgan Chase & Co.", "NYSE")],
    "JPM": [("JPM", "JPMorgan Chase & Co.", "NYSE")],
    "VISA": [("V", "Visa Inc.", "NYSE")],
    "MASTERCARD": [("MA", "Mastercard Incorporated", "NYSE")],
    "WALMART": [("WMT", "Walmart Inc.", "NYSE")],
    "WMT": [("WMT", "Walmart Inc.", "NYSE")],
    "COSTCO": [("COST", "Costco Wholesale Corporation", "NASDAQ")],
    "COST": [("COST", "Costco Wholesale Corporation", "NASDAQ")],
    "DISNEY": [("DIS", "The Walt Disney Company", "NYSE")],
    "DIS": [("DIS", "The Walt Disney Company", "NYSE")],
    "NIKE": [("NKE", "NIKE, Inc.", "NYSE")],
    "NKE": [("NKE", "NIKE, Inc.", "NYSE")],
    "COCA COLA": [("KO", "The Coca-Cola Company", "NYSE")],
    "KO": [("KO", "The Coca-Cola Company", "NYSE")],
    "PEPSI": [("PEP", "PepsiCo, Inc.", "NASDAQ")],
    "PEP": [("PEP", "PepsiCo, Inc.", "NASDAQ")],
    "MCDONALDS": [("MCD", "McDonald's Corporation", "NYSE")],
    "MCD": [("MCD", "McDonald's Corporation", "NYSE")],
    "BOEING": [("BA", "The Boeing Company", "NYSE")],
    "BA": [("BA", "The Boeing Company", "NYSE")],
    "EXXON": [("XOM", "Exxon Mobil Corporation", "NYSE")],
    "XOM": [("XOM", "Exxon Mobil Corporation", "NYSE")],
    "CHEVRON": [("CVX", "Chevron Corporation", "NYSE")],
    "CVX": [("CVX", "Chevron Corporation", "NYSE")],
    "JOHNSON & JOHNSON": [("JNJ", "Johnson & Johnson", "NYSE")],
    "JNJ": [("JNJ", "Johnson & Johnson", "NYSE")],
    "ELI LILLY": [("LLY", "Eli Lilly and Company", "NYSE")],
    "LLY": [("LLY", "Eli Lilly and Company", "NYSE")],

    # --- INDIA STOCKS (NSE / BSE - ₹ INR) ---
    "RELIANCE": [("RELIANCE.NS", "Reliance Industries Limited", "NSE"), ("RELIANCE.BO", "Reliance Industries Limited", "BSE")],
    "RELIANCE.NS": [("RELIANCE.NS", "Reliance Industries Limited", "NSE"), ("RELIANCE.BO", "Reliance Industries Limited", "BSE")],
    "RELIANCE.BO": [("RELIANCE.BO", "Reliance Industries Limited", "BSE"), ("RELIANCE.NS", "Reliance Industries Limited", "NSE")],
    "COAL INDIA": [("COALINDIA.NS", "Coal India Limited", "NSE"), ("COALINDIA.BO", "Coal India Limited", "BSE")],
    "COALINDIA": [("COALINDIA.NS", "Coal India Limited", "NSE"), ("COALINDIA.BO", "Coal India Limited", "BSE")],
    "COALINDIA.NS": [("COALINDIA.NS", "Coal India Limited", "NSE"), ("COALINDIA.BO", "Coal India Limited", "BSE")],
    "COALINDIA.BO": [("COALINDIA.BO", "Coal India Limited", "BSE"), ("COALINDIA.NS", "Coal India Limited", "NSE")],
    "COAL": [("COALINDIA.NS", "Coal India Limited", "NSE"), ("COALINDIA.BO", "Coal India Limited", "BSE")],
    "TATA MOTORS": [("TMCV.NS", "Tata Motors Limited", "NSE"), ("TMCV.BO", "Tata Motors Limited", "BSE")],
    "TATAMOTORS": [("TMCV.NS", "Tata Motors Limited", "NSE"), ("TMCV.BO", "Tata Motors Limited", "BSE")],
    "TMCV": [("TMCV.NS", "Tata Motors Limited", "NSE"), ("TMCV.BO", "Tata Motors Limited", "BSE")],
    "TMCV.NS": [("TMCV.NS", "Tata Motors Limited", "NSE"), ("TMCV.BO", "Tata Motors Limited", "BSE")],
    "TMCV.BO": [("TMCV.BO", "Tata Motors Limited", "BSE"), ("TMCV.NS", "Tata Motors Limited", "NSE")],
    "TCS": [("TCS.NS", "Tata Consultancy Services Limited", "NSE"), ("TCS.BO", "Tata Consultancy Services Limited", "BSE")],
    "TCS.NS": [("TCS.NS", "Tata Consultancy Services Limited", "NSE"), ("TCS.BO", "Tata Consultancy Services Limited", "BSE")],
    "TCS.BO": [("TCS.BO", "Tata Consultancy Services Limited", "BSE"), ("TCS.NS", "Tata Consultancy Services Limited", "NSE")],
    "INFOSYS": [("INFY.NS", "Infosys Limited", "NSE"), ("INFY.BO", "Infosys Limited", "BSE"), ("INFY", "Infosys Limited", "NYSE")],
    "INFY": [("INFY.NS", "Infosys Limited", "NSE"), ("INFY.BO", "Infosys Limited", "BSE"), ("INFY", "Infosys Limited", "NYSE")],
    "INFY.NS": [("INFY.NS", "Infosys Limited", "NSE"), ("INFY.BO", "Infosys Limited", "BSE")],
    "INFY.BO": [("INFY.BO", "Infosys Limited", "BSE"), ("INFY.NS", "Infosys Limited", "NSE")],
    "HDFC": [("HDFCBANK.NS", "HDFC Bank Limited", "NSE"), ("HDFCBANK.BO", "HDFC Bank Limited", "BSE"), ("HDB", "HDFC Bank Limited", "NYSE")],
    "HDFC BANK": [("HDFCBANK.NS", "HDFC Bank Limited", "NSE"), ("HDFCBANK.BO", "HDFC Bank Limited", "BSE"), ("HDB", "HDFC Bank Limited", "NYSE")],
    "HDFCBANK": [("HDFCBANK.NS", "HDFC Bank Limited", "NSE"), ("HDFCBANK.BO", "HDFC Bank Limited", "BSE")],
    "HDFCBANK.NS": [("HDFCBANK.NS", "HDFC Bank Limited", "NSE"), ("HDFCBANK.BO", "HDFC Bank Limited", "BSE")],
    "HDFCBANK.BO": [("HDFCBANK.BO", "HDFC Bank Limited", "BSE"), ("HDFCBANK.NS", "HDFC Bank Limited", "NSE")],
    "ICICI": [("ICICIBANK.NS", "ICICI Bank Limited", "NSE"), ("ICICIBANK.BO", "ICICI Bank Limited", "BSE"), ("IBN", "ICICI Bank Limited", "NYSE")],
    "ICICI BANK": [("ICICIBANK.NS", "ICICI Bank Limited", "NSE"), ("ICICIBANK.BO", "ICICI Bank Limited", "BSE")],
    "ICICIBANK": [("ICICIBANK.NS", "ICICI Bank Limited", "NSE"), ("ICICIBANK.BO", "ICICI Bank Limited", "BSE")],
    "ICICIBANK.NS": [("ICICIBANK.NS", "ICICI Bank Limited", "NSE"), ("ICICIBANK.BO", "ICICI Bank Limited", "BSE")],
    "ICICIBANK.BO": [("ICICIBANK.BO", "ICICI Bank Limited", "BSE"), ("ICICIBANK.NS", "ICICI Bank Limited", "NSE")],
    "STATE BANK OF INDIA": [("SBIN.NS", "State Bank of India", "NSE"), ("SBIN.BO", "State Bank of India", "BSE")],
    "SBI": [("SBIN.NS", "State Bank of India", "NSE"), ("SBIN.BO", "State Bank of India", "BSE")],
    "SBIN": [("SBIN.NS", "State Bank of India", "NSE"), ("SBIN.BO", "State Bank of India", "BSE")],
    "SBIN.NS": [("SBIN.NS", "State Bank of India", "NSE"), ("SBIN.BO", "State Bank of India", "BSE")],
    "SBIN.BO": [("SBIN.BO", "State Bank of India", "BSE"), ("SBIN.NS", "State Bank of India", "NSE")],
    "ITC": [("ITC.NS", "ITC Limited", "NSE"), ("ITC.BO", "ITC Limited", "BSE")],
    "ITC.NS": [("ITC.NS", "ITC Limited", "NSE"), ("ITC.BO", "ITC Limited", "BSE")],
    "ITC.BO": [("ITC.BO", "ITC Limited", "BSE"), ("ITC.NS", "ITC Limited", "NSE")],
    "WIPRO": [("WIPRO.NS", "Wipro Limited", "NSE"), ("WIPRO.BO", "Wipro Limited", "BSE"), ("WIT", "Wipro Limited", "NYSE")],
    "WIPRO.NS": [("WIPRO.NS", "Wipro Limited", "NSE"), ("WIPRO.BO", "Wipro Limited", "BSE")],
    "WIPRO.BO": [("WIPRO.BO", "Wipro Limited", "BSE"), ("WIPRO.NS", "Wipro Limited", "NSE")],
    "LARSEN": [("LT.NS", "Larsen & Toubro Limited", "NSE"), ("LT.BO", "Larsen & Toubro Limited", "BSE")],
    "L&T": [("LT.NS", "Larsen & Toubro Limited", "NSE"), ("LT.BO", "Larsen & Toubro Limited", "BSE")],
    "LT": [("LT.NS", "Larsen & Toubro Limited", "NSE"), ("LT.BO", "Larsen & Toubro Limited", "BSE")],
    "LT.NS": [("LT.NS", "Larsen & Toubro Limited", "NSE"), ("LT.BO", "Larsen & Toubro Limited", "BSE")],
    "LT.BO": [("LT.BO", "Larsen & Toubro Limited", "BSE"), ("LT.NS", "Larsen & Toubro Limited", "NSE")],
    "AIRTEL": [("BHARTIARTL.NS", "Bharti Airtel Limited", "NSE"), ("BHARTIARTL.BO", "Bharti Airtel Limited", "BSE")],
    "BHARTI AIRTEL": [("BHARTIARTL.NS", "Bharti Airtel Limited", "NSE"), ("BHARTIARTL.BO", "Bharti Airtel Limited", "BSE")],
    "BHARTIARTL": [("BHARTIARTL.NS", "Bharti Airtel Limited", "NSE"), ("BHARTIARTL.BO", "Bharti Airtel Limited", "BSE")],
    "BHARTIARTL.NS": [("BHARTIARTL.NS", "Bharti Airtel Limited", "NSE"), ("BHARTIARTL.BO", "Bharti Airtel Limited", "BSE")],
    "BHARTIARTL.BO": [("BHARTIARTL.BO", "Bharti Airtel Limited", "BSE"), ("BHARTIARTL.NS", "Bharti Airtel Limited", "NSE")],
    "MARUTI": [("MARUTI.NS", "Maruti Suzuki India Limited", "NSE"), ("MARUTI.BO", "Maruti Suzuki India Limited", "BSE")],
    "MARUTI SUZUKI": [("MARUTI.NS", "Maruti Suzuki India Limited", "NSE"), ("MARUTI.BO", "Maruti Suzuki India Limited", "BSE")],
    "MARUTI.NS": [("MARUTI.NS", "Maruti Suzuki India Limited", "NSE"), ("MARUTI.BO", "Maruti Suzuki India Limited", "BSE")],
    "MARUTI.BO": [("MARUTI.BO", "Maruti Suzuki India Limited", "BSE"), ("MARUTI.NS", "Maruti Suzuki India Limited", "NSE")],
    "HINDUSTAN UNILEVER": [("HINDUNILVR.NS", "Hindustan Unilever Limited", "NSE"), ("HINDUNILVR.BO", "Hindustan Unilever Limited", "BSE")],
    "HUL": [("HINDUNILVR.NS", "Hindustan Unilever Limited", "NSE"), ("HINDUNILVR.BO", "Hindustan Unilever Limited", "BSE")],
    "HINDUNILVR": [("HINDUNILVR.NS", "Hindustan Unilever Limited", "NSE"), ("HINDUNILVR.BO", "Hindustan Unilever Limited", "BSE")],
    "HINDUNILVR.NS": [("HINDUNILVR.NS", "Hindustan Unilever Limited", "NSE"), ("HINDUNILVR.BO", "Hindustan Unilever Limited", "BSE")],
    "HINDUNILVR.BO": [("HINDUNILVR.BO", "Hindustan Unilever Limited", "BSE"), ("HINDUNILVR.NS", "Hindustan Unilever Limited", "NSE")],
    "TATA STEEL": [("TATASTEEL.NS", "Tata Steel Limited", "NSE"), ("TATASTEEL.BO", "Tata Steel Limited", "BSE")],
    "TATASTEEL": [("TATASTEEL.NS", "Tata Steel Limited", "NSE"), ("TATASTEEL.BO", "Tata Steel Limited", "BSE")],
    "TATASTEEL.NS": [("TATASTEEL.NS", "Tata Steel Limited", "NSE"), ("TATASTEEL.BO", "Tata Steel Limited", "BSE")],
    "TATASTEEL.BO": [("TATASTEEL.BO", "Tata Steel Limited", "BSE"), ("TATASTEEL.NS", "Tata Steel Limited", "NSE")],
    "BAJAJ FINANCE": [("BAJFINANCE.NS", "Bajaj Finance Limited", "NSE"), ("BAJFINANCE.BO", "Bajaj Finance Limited", "BSE")],
    "BAJFINANCE": [("BAJFINANCE.NS", "Bajaj Finance Limited", "NSE"), ("BAJFINANCE.BO", "Bajaj Finance Limited", "BSE")],
    "KOTAK": [("KOTAKBANK.NS", "Kotak Mahindra Bank Limited", "NSE"), ("KOTAKBANK.BO", "Kotak Mahindra Bank Limited", "BSE")],
    "KOTAK BANK": [("KOTAKBANK.NS", "Kotak Mahindra Bank Limited", "NSE"), ("KOTAKBANK.BO", "Kotak Mahindra Bank Limited", "BSE")],
    "KOTAKBANK": [("KOTAKBANK.NS", "Kotak Mahindra Bank Limited", "NSE"), ("KOTAKBANK.BO", "Kotak Mahindra Bank Limited", "BSE")],
    "AXIS BANK": [("AXISBANK.NS", "Axis Bank Limited", "NSE"), ("AXISBANK.BO", "Axis Bank Limited", "BSE")],
    "AXISBANK": [("AXISBANK.NS", "Axis Bank Limited", "NSE"), ("AXISBANK.BO", "Axis Bank Limited", "BSE")],
    "ASIAN PAINTS": [("ASIANPAINT.NS", "Asian Paints Limited", "NSE"), ("ASIANPAINT.BO", "Asian Paints Limited", "BSE")],
    "ASIANPAINT": [("ASIANPAINT.NS", "Asian Paints Limited", "NSE"), ("ASIANPAINT.BO", "Asian Paints Limited", "BSE")],
    "SUN PHARMA": [("SUNPHARMA.NS", "Sun Pharmaceutical Industries Limited", "NSE"), ("SUNPHARMA.BO", "Sun Pharmaceutical Industries Limited", "BSE")],
    "SUNPHARMA": [("SUNPHARMA.NS", "Sun Pharmaceutical Industries Limited", "NSE"), ("SUNPHARMA.BO", "Sun Pharmaceutical Industries Limited", "BSE")],
    "TITAN": [("TITAN.NS", "Titan Company Limited", "NSE"), ("TITAN.BO", "Titan Company Limited", "BSE")],
    "ADANI": [("ADANIENT.NS", "Adani Enterprises Limited", "NSE"), ("ADANIENT.BO", "Adani Enterprises Limited", "BSE"), ("ADANIPORTS.NS", "Adani Ports Limited", "NSE"), ("ADANIPORTS.BO", "Adani Ports Limited", "BSE")],
    "ADANI ENTERPRISES": [("ADANIENT.NS", "Adani Enterprises Limited", "NSE"), ("ADANIENT.BO", "Adani Enterprises Limited", "BSE")],
    "ADANI PORTS": [("ADANIPORTS.NS", "Adani Ports and Special Economic Zone Limited", "NSE"), ("ADANIPORTS.BO", "Adani Ports and Special Economic Zone Limited", "BSE")],
    "NTPC": [("NTPC.NS", "NTPC Limited", "NSE"), ("NTPC.BO", "NTPC Limited", "BSE")],
    "ONGC": [("ONGC.NS", "Oil and Natural Gas Corporation Limited", "NSE"), ("ONGC.BO", "Oil and Natural Gas Corporation Limited", "BSE")],
    "POWER GRID": [("POWERGRID.NS", "Power Grid Corporation of India Limited", "NSE"), ("POWERGRID.BO", "Power Grid Corporation of India Limited", "BSE")],
    "POWERGRID": [("POWERGRID.NS", "Power Grid Corporation of India Limited", "NSE"), ("POWERGRID.BO", "Power Grid Corporation of India Limited", "BSE")],
    "MAHINDRA": [("M&M.NS", "Mahindra & Mahindra Limited", "NSE"), ("M&M.BO", "Mahindra & Mahindra Limited", "BSE")],
    "M&M": [("M&M.NS", "Mahindra & Mahindra Limited", "NSE"), ("M&M.BO", "Mahindra & Mahindra Limited", "BSE")],
    "HCL TECH": [("HCLTECH.NS", "HCL Technologies Limited", "NSE"), ("HCLTECH.BO", "HCL Technologies Limited", "BSE")],
    "HCLTECH": [("HCLTECH.NS", "HCL Technologies Limited", "NSE"), ("HCLTECH.BO", "HCL Technologies Limited", "BSE")],
    "TECH MAHINDRA": [("TECHM.NS", "Tech Mahindra Limited", "NSE"), ("TECHM.BO", "Tech Mahindra Limited", "BSE")],
    "TECHM": [("TECHM.NS", "Tech Mahindra Limited", "NSE"), ("TECHM.BO", "Tech Mahindra Limited", "BSE")],
    "ZOMATO": [("ZOMATO.NS", "Zomato Limited", "NSE"), ("ZOMATO.BO", "Zomato Limited", "BSE")],
    "SWIGGY": [("SWIGGY.NS", "Swiggy Limited", "NSE"), ("SWIGGY.BO", "Swiggy Limited", "BSE")],
    "BEL": [("BEL.NS", "Bharat Electronics Limited", "NSE"), ("BEL.BO", "Bharat Electronics Limited", "BSE")],
    "BHARAT ELECTRONICS": [("BEL.NS", "Bharat Electronics Limited", "NSE"), ("BEL.BO", "Bharat Electronics Limited", "BSE")],
    "HAL": [("HAL.NS", "Hindustan Aeronautics Limited", "NSE"), ("HAL.BO", "Hindustan Aeronautics Limited", "BSE")],
    "HINDUSTAN AERONAUTICS": [("HAL.NS", "Hindustan Aeronautics Limited", "NSE"), ("HAL.BO", "Hindustan Aeronautics Limited", "BSE")],
    "TRENT": [("TRENT.NS", "Trent Limited", "NSE"), ("TRENT.BO", "Trent Limited", "BSE")],

    # --- INDIA PSU / ENERGY / INFRA (NSE / BSE - ₹ INR) ---
    # REC Limited (Rural Electrification Corporation)
    "REC": [("RECLTD.NS", "REC Limited", "NSE"), ("RECLTD.BO", "REC Limited", "BSE")],
    "RECLTD": [("RECLTD.NS", "REC Limited", "NSE"), ("RECLTD.BO", "REC Limited", "BSE")],
    "RECLTD.NS": [("RECLTD.NS", "REC Limited", "NSE"), ("RECLTD.BO", "REC Limited", "BSE")],
    "RECLTD.BO": [("RECLTD.BO", "REC Limited", "BSE"), ("RECLTD.NS", "REC Limited", "NSE")],
    "REC LIMITED": [("RECLTD.NS", "REC Limited", "NSE"), ("RECLTD.BO", "REC Limited", "BSE")],
    "RURAL ELECTRIFICATION": [("RECLTD.NS", "REC Limited", "NSE"), ("RECLTD.BO", "REC Limited", "BSE")],
    "RURAL ELECTRIFICATION CORPORATION": [("RECLTD.NS", "REC Limited", "NSE"), ("RECLTD.BO", "REC Limited", "BSE")],
    "RURAL ELECTRIFICATION CORPORATION LIMITED": [("RECLTD.NS", "REC Limited", "NSE"), ("RECLTD.BO", "REC Limited", "BSE")],

    # BHEL (Bharat Heavy Electricals Limited)
    "BHEL": [("BHEL.NS", "Bharat Heavy Electricals Limited", "NSE"), ("BHEL.BO", "Bharat Heavy Electricals Limited", "BSE")],
    "BHEL.NS": [("BHEL.NS", "Bharat Heavy Electricals Limited", "NSE"), ("BHEL.BO", "Bharat Heavy Electricals Limited", "BSE")],
    "BHEL.BO": [("BHEL.BO", "Bharat Heavy Electricals Limited", "BSE"), ("BHEL.NS", "Bharat Heavy Electricals Limited", "NSE")],
    "BHARAT HEAVY ELECTRICALS": [("BHEL.NS", "Bharat Heavy Electricals Limited", "NSE"), ("BHEL.BO", "Bharat Heavy Electricals Limited", "BSE")],
    "BHARAT HEAVY": [("BHEL.NS", "Bharat Heavy Electricals Limited", "NSE"), ("BHEL.BO", "Bharat Heavy Electricals Limited", "BSE")],

    # IREDA (Indian Renewable Energy Development Agency)
    "IREDA": [("IREDA.NS", "Indian Renewable Energy Development Agency Limited", "NSE"), ("IREDA.BO", "Indian Renewable Energy Development Agency Limited", "BSE")],
    "IREDA.NS": [("IREDA.NS", "Indian Renewable Energy Development Agency Limited", "NSE"), ("IREDA.BO", "Indian Renewable Energy Development Agency Limited", "BSE")],
    "IREDA.BO": [("IREDA.BO", "Indian Renewable Energy Development Agency Limited", "BSE"), ("IREDA.NS", "Indian Renewable Energy Development Agency Limited", "NSE")],
    "INDIAN RENEWABLE ENERGY": [("IREDA.NS", "Indian Renewable Energy Development Agency Limited", "NSE"), ("IREDA.BO", "Indian Renewable Energy Development Agency Limited", "BSE")],

    # IRFC (Indian Railway Finance Corporation)
    "IRFC": [("IRFC.NS", "Indian Railway Finance Corporation Limited", "NSE"), ("IRFC.BO", "Indian Railway Finance Corporation Limited", "BSE")],
    "IRFC.NS": [("IRFC.NS", "Indian Railway Finance Corporation Limited", "NSE"), ("IRFC.BO", "Indian Railway Finance Corporation Limited", "BSE")],
    "IRFC.BO": [("IRFC.BO", "Indian Railway Finance Corporation Limited", "BSE"), ("IRFC.NS", "Indian Railway Finance Corporation Limited", "NSE")],
    "INDIAN RAILWAY FINANCE": [("IRFC.NS", "Indian Railway Finance Corporation Limited", "NSE"), ("IRFC.BO", "Indian Railway Finance Corporation Limited", "BSE")],

    # SAIL (Steel Authority of India)
    "SAIL": [("SAIL.NS", "Steel Authority of India Limited", "NSE"), ("SAIL.BO", "Steel Authority of India Limited", "BSE")],
    "SAIL.NS": [("SAIL.NS", "Steel Authority of India Limited", "NSE"), ("SAIL.BO", "Steel Authority of India Limited", "BSE")],
    "SAIL.BO": [("SAIL.BO", "Steel Authority of India Limited", "BSE"), ("SAIL.NS", "Steel Authority of India Limited", "NSE")],
    "STEEL AUTHORITY": [("SAIL.NS", "Steel Authority of India Limited", "NSE"), ("SAIL.BO", "Steel Authority of India Limited", "BSE")],

    # GAIL (Gas Authority of India)
    "GAIL": [("GAIL.NS", "GAIL (India) Limited", "NSE"), ("GAIL.BO", "GAIL (India) Limited", "BSE")],
    "GAIL.NS": [("GAIL.NS", "GAIL (India) Limited", "NSE"), ("GAIL.BO", "GAIL (India) Limited", "BSE")],
    "GAIL.BO": [("GAIL.BO", "GAIL (India) Limited", "BSE"), ("GAIL.NS", "GAIL (India) Limited", "NSE")],
    "GAS AUTHORITY": [("GAIL.NS", "GAIL (India) Limited", "NSE"), ("GAIL.BO", "GAIL (India) Limited", "BSE")],

    # BPCL (Bharat Petroleum)
    "BPCL": [("BPCL.NS", "Bharat Petroleum Corporation Limited", "NSE"), ("BPCL.BO", "Bharat Petroleum Corporation Limited", "BSE")],
    "BPCL.NS": [("BPCL.NS", "Bharat Petroleum Corporation Limited", "NSE"), ("BPCL.BO", "Bharat Petroleum Corporation Limited", "BSE")],
    "BPCL.BO": [("BPCL.BO", "Bharat Petroleum Corporation Limited", "BSE"), ("BPCL.NS", "Bharat Petroleum Corporation Limited", "NSE")],
    "BHARAT PETROLEUM": [("BPCL.NS", "Bharat Petroleum Corporation Limited", "NSE"), ("BPCL.BO", "Bharat Petroleum Corporation Limited", "BSE")],

    # IOC (Indian Oil Corporation)
    "IOC": [("IOC.NS", "Indian Oil Corporation Limited", "NSE"), ("IOC.BO", "Indian Oil Corporation Limited", "BSE")],
    "IOC.NS": [("IOC.NS", "Indian Oil Corporation Limited", "NSE"), ("IOC.BO", "Indian Oil Corporation Limited", "BSE")],
    "IOC.BO": [("IOC.BO", "Indian Oil Corporation Limited", "BSE"), ("IOC.NS", "Indian Oil Corporation Limited", "NSE")],
    "INDIAN OIL": [("IOC.NS", "Indian Oil Corporation Limited", "NSE"), ("IOC.BO", "Indian Oil Corporation Limited", "BSE")],
    "INDIAN OIL CORPORATION": [("IOC.NS", "Indian Oil Corporation Limited", "NSE"), ("IOC.BO", "Indian Oil Corporation Limited", "BSE")],

    # HPCL (Hindustan Petroleum)
    "HPCL": [("HPCL.NS", "Hindustan Petroleum Corporation Limited", "NSE"), ("HPCL.BO", "Hindustan Petroleum Corporation Limited", "BSE")],
    "HPCL.NS": [("HPCL.NS", "Hindustan Petroleum Corporation Limited", "NSE"), ("HPCL.BO", "Hindustan Petroleum Corporation Limited", "BSE")],
    "HPCL.BO": [("HPCL.BO", "Hindustan Petroleum Corporation Limited", "BSE"), ("HPCL.NS", "Hindustan Petroleum Corporation Limited", "NSE")],
    "HINDUSTAN PETROLEUM": [("HPCL.NS", "Hindustan Petroleum Corporation Limited", "NSE"), ("HPCL.BO", "Hindustan Petroleum Corporation Limited", "BSE")],

    # NHPC (National Hydroelectric Power)
    "NHPC": [("NHPC.NS", "NHPC Limited", "NSE"), ("NHPC.BO", "NHPC Limited", "BSE")],
    "NHPC.NS": [("NHPC.NS", "NHPC Limited", "NSE"), ("NHPC.BO", "NHPC Limited", "BSE")],
    "NHPC.BO": [("NHPC.BO", "NHPC Limited", "BSE"), ("NHPC.NS", "NHPC Limited", "NSE")],
    "NATIONAL HYDROELECTRIC": [("NHPC.NS", "NHPC Limited", "NSE"), ("NHPC.BO", "NHPC Limited", "BSE")],

    # SJVN (Satluj Jal Vidyut Nigam)
    "SJVN": [("SJVN.NS", "SJVN Limited", "NSE"), ("SJVN.BO", "SJVN Limited", "BSE")],
    "SJVN.NS": [("SJVN.NS", "SJVN Limited", "NSE"), ("SJVN.BO", "SJVN Limited", "BSE")],
    "SJVN.BO": [("SJVN.BO", "SJVN Limited", "BSE"), ("SJVN.NS", "SJVN Limited", "NSE")],
    "SATLUJ": [("SJVN.NS", "SJVN Limited", "NSE"), ("SJVN.BO", "SJVN Limited", "BSE")],

    # NMDC (National Mineral Development Corporation)
    "NMDC": [("NMDC.NS", "NMDC Limited", "NSE"), ("NMDC.BO", "NMDC Limited", "BSE")],
    "NMDC.NS": [("NMDC.NS", "NMDC Limited", "NSE"), ("NMDC.BO", "NMDC Limited", "BSE")],
    "NMDC.BO": [("NMDC.BO", "NMDC Limited", "BSE"), ("NMDC.NS", "NMDC Limited", "NSE")],
    "NATIONAL MINERAL": [("NMDC.NS", "NMDC Limited", "NSE"), ("NMDC.BO", "NMDC Limited", "BSE")],

    # NALCO (National Aluminium Company)
    "NALCO": [("NATIONALUM.NS", "National Aluminium Company Limited", "NSE"), ("NATIONALUM.BO", "National Aluminium Company Limited", "BSE")],
    "NATIONALUM": [("NATIONALUM.NS", "National Aluminium Company Limited", "NSE"), ("NATIONALUM.BO", "National Aluminium Company Limited", "BSE")],
    "NATIONAL ALUMINIUM": [("NATIONALUM.NS", "National Aluminium Company Limited", "NSE"), ("NATIONALUM.BO", "National Aluminium Company Limited", "BSE")],

    # Mazagon Dock (Mazagon Dock Shipbuilders)
    "MAZDOCK": [("MAZDOCK.NS", "Mazagon Dock Shipbuilders Limited", "NSE"), ("MAZDOCK.BO", "Mazagon Dock Shipbuilders Limited", "BSE")],
    "MAZAGON DOCK": [("MAZDOCK.NS", "Mazagon Dock Shipbuilders Limited", "NSE"), ("MAZDOCK.BO", "Mazagon Dock Shipbuilders Limited", "BSE")],
    "MAZAGON": [("MAZDOCK.NS", "Mazagon Dock Shipbuilders Limited", "NSE"), ("MAZDOCK.BO", "Mazagon Dock Shipbuilders Limited", "BSE")],

    # BDL (Bharat Dynamics Limited)
    "BDL": [("BDL.NS", "Bharat Dynamics Limited", "NSE"), ("BDL.BO", "Bharat Dynamics Limited", "BSE")],
    "BHARAT DYNAMICS": [("BDL.NS", "Bharat Dynamics Limited", "NSE"), ("BDL.BO", "Bharat Dynamics Limited", "BSE")],

    # COCHIN SHIPYARD
    "COCHINSHIP": [("COCHINSHIP.NS", "Cochin Shipyard Limited", "NSE"), ("COCHINSHIP.BO", "Cochin Shipyard Limited", "BSE")],
    "COCHIN SHIPYARD": [("COCHINSHIP.NS", "Cochin Shipyard Limited", "NSE"), ("COCHINSHIP.BO", "Cochin Shipyard Limited", "BSE")],

    # GRSE (Garden Reach Shipbuilders)
    "GRSE": [("GRSE.NS", "Garden Reach Shipbuilders & Engineers Limited", "NSE"), ("GRSE.BO", "Garden Reach Shipbuilders & Engineers Limited", "BSE")],
    "GARDEN REACH": [("GRSE.NS", "Garden Reach Shipbuilders & Engineers Limited", "NSE"), ("GRSE.BO", "Garden Reach Shipbuilders & Engineers Limited", "BSE")],

    # HUDCO (Housing & Urban Development Corporation)
    "HUDCO": [("HUDCO.NS", "Housing and Urban Development Corporation Limited", "NSE"), ("HUDCO.BO", "Housing and Urban Development Corporation Limited", "BSE")],
    "HOUSING URBAN DEVELOPMENT": [("HUDCO.NS", "Housing and Urban Development Corporation Limited", "NSE"), ("HUDCO.BO", "Housing and Urban Development Corporation Limited", "BSE")],

    # NBCC (National Buildings Construction Corporation)
    "NBCC": [("NBCC.NS", "NBCC (India) Limited", "NSE"), ("NBCC.BO", "NBCC (India) Limited", "BSE")],
    "NATIONAL BUILDINGS": [("NBCC.NS", "NBCC (India) Limited", "NSE"), ("NBCC.BO", "NBCC (India) Limited", "BSE")],

    # RVNL (Rail Vikas Nigam Limited)
    "RVNL": [("RVNL.NS", "Rail Vikas Nigam Limited", "NSE"), ("RVNL.BO", "Rail Vikas Nigam Limited", "BSE")],
    "RAIL VIKAS": [("RVNL.NS", "Rail Vikas Nigam Limited", "NSE"), ("RVNL.BO", "Rail Vikas Nigam Limited", "BSE")],
    "RAIL VIKAS NIGAM": [("RVNL.NS", "Rail Vikas Nigam Limited", "NSE"), ("RVNL.BO", "Rail Vikas Nigam Limited", "BSE")],

    # MRPL (Mangalore Refinery)
    "MRPL": [("MRPL.NS", "Mangalore Refinery and Petrochemicals Limited", "NSE"), ("MRPL.BO", "Mangalore Refinery and Petrochemicals Limited", "BSE")],
    "MANGALORE REFINERY": [("MRPL.NS", "Mangalore Refinery and Petrochemicals Limited", "NSE"), ("MRPL.BO", "Mangalore Refinery and Petrochemicals Limited", "BSE")],

    # CPCL (Chennai Petroleum)
    "CPCL": [("CPCL.NS", "Chennai Petroleum Corporation Limited", "NSE"), ("CPCL.BO", "Chennai Petroleum Corporation Limited", "BSE")],
    "CHENNAI PETROLEUM": [("CPCL.NS", "Chennai Petroleum Corporation Limited", "NSE"), ("CPCL.BO", "Chennai Petroleum Corporation Limited", "BSE")],

    # BEML (Bharat Earth Movers)
    "BEML": [("BEML.NS", "BEML Limited", "NSE"), ("BEML.BO", "BEML Limited", "BSE")],
    "BHARAT EARTH MOVERS": [("BEML.NS", "BEML Limited", "NSE"), ("BEML.BO", "BEML Limited", "BSE")],

    # MOIL (Manganese Ore India)
    "MOIL": [("MOIL.NS", "MOIL Limited", "NSE"), ("MOIL.BO", "MOIL Limited", "BSE")],
    "MANGANESE ORE": [("MOIL.NS", "MOIL Limited", "NSE"), ("MOIL.BO", "MOIL Limited", "BSE")],

    # Hindustan Copper
    "HINDCOPPER": [("HINDCOPPER.NS", "Hindustan Copper Limited", "NSE"), ("HINDCOPPER.BO", "Hindustan Copper Limited", "BSE")],
    "HINDUSTAN COPPER": [("HINDCOPPER.NS", "Hindustan Copper Limited", "NSE"), ("HINDCOPPER.BO", "Hindustan Copper Limited", "BSE")],

    # NTPC.NS (already present, adding full alias)
    "NTPC.NS": [("NTPC.NS", "NTPC Limited", "NSE"), ("NTPC.BO", "NTPC Limited", "BSE")],
    "NTPC.BO": [("NTPC.BO", "NTPC Limited", "BSE"), ("NTPC.NS", "NTPC Limited", "NSE")],
    "NATIONAL THERMAL POWER": [("NTPC.NS", "NTPC Limited", "NSE"), ("NTPC.BO", "NTPC Limited", "BSE")],

    # ONGC full alias
    "ONGC.NS": [("ONGC.NS", "Oil and Natural Gas Corporation Limited", "NSE"), ("ONGC.BO", "Oil and Natural Gas Corporation Limited", "BSE")],
    "ONGC.BO": [("ONGC.BO", "Oil and Natural Gas Corporation Limited", "BSE"), ("ONGC.NS", "Oil and Natural Gas Corporation Limited", "NSE")],
    "OIL AND NATURAL GAS": [("ONGC.NS", "Oil and Natural Gas Corporation Limited", "NSE"), ("ONGC.BO", "Oil and Natural Gas Corporation Limited", "BSE")],
    "OIL NATURAL GAS CORPORATION": [("ONGC.NS", "Oil and Natural Gas Corporation Limited", "NSE"), ("ONGC.BO", "Oil and Natural Gas Corporation Limited", "BSE")],

    # Power Grid full alias
    "POWER GRID CORPORATION": [("POWERGRID.NS", "Power Grid Corporation of India Limited", "NSE"), ("POWERGRID.BO", "Power Grid Corporation of India Limited", "BSE")],
    "POWERGRID.NS": [("POWERGRID.NS", "Power Grid Corporation of India Limited", "NSE"), ("POWERGRID.BO", "Power Grid Corporation of India Limited", "BSE")],
    "POWERGRID.BO": [("POWERGRID.BO", "Power Grid Corporation of India Limited", "BSE"), ("POWERGRID.NS", "Power Grid Corporation of India Limited", "NSE")],

    # Adani group tickers
    "ADANIENT": [("ADANIENT.NS", "Adani Enterprises Limited", "NSE"), ("ADANIENT.BO", "Adani Enterprises Limited", "BSE")],
    "ADANIENT.NS": [("ADANIENT.NS", "Adani Enterprises Limited", "NSE"), ("ADANIENT.BO", "Adani Enterprises Limited", "BSE")],
    "ADANIENT.BO": [("ADANIENT.BO", "Adani Enterprises Limited", "BSE"), ("ADANIENT.NS", "Adani Enterprises Limited", "NSE")],
    "ADANIPORTS": [("ADANIPORTS.NS", "Adani Ports and Special Economic Zone Limited", "NSE"), ("ADANIPORTS.BO", "Adani Ports and Special Economic Zone Limited", "BSE")],
    "ADANIPORTS.NS": [("ADANIPORTS.NS", "Adani Ports and Special Economic Zone Limited", "NSE"), ("ADANIPORTS.BO", "Adani Ports and Special Economic Zone Limited", "BSE")],
    "ADANI PORTS": [("ADANIPORTS.NS", "Adani Ports and Special Economic Zone Limited", "NSE"), ("ADANIPORTS.BO", "Adani Ports and Special Economic Zone Limited", "BSE")],
    "ADANI GREEN": [("ADANIGREEN.NS", "Adani Green Energy Limited", "NSE"), ("ADANIGREEN.BO", "Adani Green Energy Limited", "BSE")],
    "ADANIGREEN": [("ADANIGREEN.NS", "Adani Green Energy Limited", "NSE"), ("ADANIGREEN.BO", "Adani Green Energy Limited", "BSE")],
    "ADANI POWER": [("ADANIPOWER.NS", "Adani Power Limited", "NSE"), ("ADANIPOWER.BO", "Adani Power Limited", "BSE")],
    "ADANIPOWER": [("ADANIPOWER.NS", "Adani Power Limited", "NSE"), ("ADANIPOWER.BO", "Adani Power Limited", "BSE")],

    # Additional Private Companies
    "SUNPHARMA": [("SUNPHARMA.NS", "Sun Pharmaceutical Industries Limited", "NSE"), ("SUNPHARMA.BO", "Sun Pharmaceutical Industries Limited", "BSE")],
    "SUN PHARMA": [("SUNPHARMA.NS", "Sun Pharmaceutical Industries Limited", "NSE"), ("SUNPHARMA.BO", "Sun Pharmaceutical Industries Limited", "BSE")],
    "TITAN": [("TITAN.NS", "Titan Company Limited", "NSE"), ("TITAN.BO", "Titan Company Limited", "BSE")],
    "BAJAJ FINANCE": [("BAJFINANCE.NS", "Bajaj Finance Limited", "NSE"), ("BAJFINANCE.BO", "Bajaj Finance Limited", "BSE")],
    "BAJAJ FINSERV": [("BAJAJFINSV.NS", "Bajaj Finserv Limited", "NSE"), ("BAJAJFINSV.BO", "Bajaj Finserv Limited", "BSE")],
    "BAJAJFINSV": [("BAJAJFINSV.NS", "Bajaj Finserv Limited", "NSE"), ("BAJAJFINSV.BO", "Bajaj Finserv Limited", "BSE")],
    "ULTRA TECH": [("ULTRACEMCO.NS", "UltraTech Cement Limited", "NSE"), ("ULTRACEMCO.BO", "UltraTech Cement Limited", "BSE")],
    "ULTRATECH": [("ULTRACEMCO.NS", "UltraTech Cement Limited", "NSE"), ("ULTRACEMCO.BO", "UltraTech Cement Limited", "BSE")],
    "ULTRACEMCO": [("ULTRACEMCO.NS", "UltraTech Cement Limited", "NSE"), ("ULTRACEMCO.BO", "UltraTech Cement Limited", "BSE")],
    "DMART": [("DMART.NS", "Avenue Supermarts Limited (DMart)", "NSE"), ("DMART.BO", "Avenue Supermarts Limited (DMart)", "BSE")],
    "AVENUE SUPERMARTS": [("DMART.NS", "Avenue Supermarts Limited (DMart)", "NSE"), ("DMART.BO", "Avenue Supermarts Limited (DMart)", "BSE")],
    "NIFTY": [("^NSEI", "Nifty 50 Index", "NSE")],
    "SENSEX": [("^BSESN", "BSE Sensex Index", "BSE")],
    "NIFTY50": [("^NSEI", "Nifty 50 Index", "NSE")],

    # --- JAPAN STOCKS (TSE - ¥ JPY) ---
    "TOYOTA": [("7203.T", "Toyota Motor Corporation", "Tokyo Stock Exchange"), ("TM", "Toyota Motor Corp.", "NYSE")],
    "7203.T": [("7203.T", "Toyota Motor Corporation", "Tokyo Stock Exchange")],
    "7203": [("7203.T", "Toyota Motor Corporation", "Tokyo Stock Exchange")],
    "SONY": [("6758.T", "Sony Group Corporation", "Tokyo Stock Exchange"), ("SONY", "Sony Group Corporation", "NYSE")],
    "6758.T": [("6758.T", "Sony Group Corporation", "Tokyo Stock Exchange")],
    "6758": [("6758.T", "Sony Group Corporation", "Tokyo Stock Exchange")],
    "SOFTBANK": [("9984.T", "SoftBank Group Corp.", "Tokyo Stock Exchange")],
    "9984.T": [("9984.T", "SoftBank Group Corp.", "Tokyo Stock Exchange")],
    "9984": [("9984.T", "SoftBank Group Corp.", "Tokyo Stock Exchange")],
    "NINTENDO": [("7974.T", "Nintendo Co., Ltd.", "Tokyo Stock Exchange")],
    "7974.T": [("7974.T", "Nintendo Co., Ltd.", "Tokyo Stock Exchange")],
    "7974": [("7974.T", "Nintendo Co., Ltd.", "Tokyo Stock Exchange")],
    "HONDA": [("7267.T", "Honda Motor Co., Ltd.", "Tokyo Stock Exchange"), ("HMC", "Honda Motor Co., Ltd.", "NYSE")],
    "7267.T": [("7267.T", "Honda Motor Co., Ltd.", "Tokyo Stock Exchange")],
    "HITACHI": [("6501.T", "Hitachi, Ltd.", "Tokyo Stock Exchange")],
    "6501.T": [("6501.T", "Hitachi, Ltd.", "Tokyo Stock Exchange")],
    "MITSUBISHI": [("8058.T", "Mitsubishi Corporation", "Tokyo Stock Exchange")],
    "8058.T": [("8058.T", "Mitsubishi Corporation", "Tokyo Stock Exchange")],
    "TOKYO ELECTRON": [("8035.T", "Tokyo Electron Limited", "Tokyo Stock Exchange")],
    "8035.T": [("8035.T", "Tokyo Electron Limited", "Tokyo Stock Exchange")],
    "FAST RETAILING": [("9983.T", "Fast Retailing Co., Ltd. (Uniqlo)", "Tokyo Stock Exchange")],
    "UNIQLO": [("9983.T", "Fast Retailing Co., Ltd. (Uniqlo)", "Tokyo Stock Exchange")],
    "9983.T": [("9983.T", "Fast Retailing Co., Ltd. (Uniqlo)", "Tokyo Stock Exchange")],
    "KEYENCE": [("6861.T", "Keyence Corporation", "Tokyo Stock Exchange")],
    "CANON": [("7751.T", "Canon Inc.", "Tokyo Stock Exchange")],
    "PANASONIC": [("6752.T", "Panasonic Holdings Corp.", "Tokyo Stock Exchange")],

    # --- COMMODITIES, PRECIOUS METALS & BENCHMARK INDICES ---
    "GOLD": [
        ("GC=F", "Gold Spot / Futures (COMEX - XAU/USD)", "COMEX"),
        ("GLD", "SPDR Gold Shares (US ETF)", "NYSEArca"),
        ("GOLDBEES.NS", "Nippon India ETF Gold BeES", "NSE"),
        ("GOLDBEES.BO", "Nippon India ETF Gold BeES", "BSE"),
    ],
    "GOLD SPOT": [
        ("GC=F", "Gold Spot / Futures (COMEX - XAU/USD)", "COMEX"),
        ("GLD", "SPDR Gold Shares (US ETF)", "NYSEArca"),
        ("GOLDBEES.NS", "Nippon India ETF Gold BeES", "NSE"),
        ("GOLDBEES.BO", "Nippon India ETF Gold BeES", "BSE"),
    ],
    "GOLD SPOT US DOLLAR": [
        ("GC=F", "Gold Spot / Futures (COMEX - XAU/USD)", "COMEX"),
        ("GLD", "SPDR Gold Shares (US ETF)", "NYSEArca"),
        ("GOLDBEES.NS", "Nippon India ETF Gold BeES", "NSE"),
        ("GOLDBEES.BO", "Nippon India ETF Gold BeES", "BSE"),
    ],
    "XAU": [
        ("GC=F", "Gold Spot / Futures (COMEX - XAU/USD)", "COMEX"),
        ("GLD", "SPDR Gold Shares (US ETF)", "NYSEArca"),
        ("GOLDBEES.NS", "Nippon India ETF Gold BeES", "NSE"),
        ("GOLDBEES.BO", "Nippon India ETF Gold BeES", "BSE"),
    ],
    "XAUUSD": [
        ("GC=F", "Gold Spot / Futures (COMEX - XAU/USD)", "COMEX"),
        ("GLD", "SPDR Gold Shares (US ETF)", "NYSEArca"),
        ("GOLDBEES.NS", "Nippon India ETF Gold BeES", "NSE"),
    ],
    "XAU/USD": [
        ("GC=F", "Gold Spot / Futures (COMEX - XAU/USD)", "COMEX"),
        ("GLD", "SPDR Gold Shares (US ETF)", "NYSEArca"),
        ("GOLDBEES.NS", "Nippon India ETF Gold BeES", "NSE"),
    ],
    "XAU/USD (SPOT GOLD)": [
        ("GC=F", "Gold Spot / Futures (COMEX - XAU/USD)", "COMEX"),
        ("GLD", "SPDR Gold Shares (US ETF)", "NYSEArca"),
        ("GOLDBEES.NS", "Nippon India ETF Gold BeES", "NSE"),
    ],
    "SPOT GOLD": [
        ("GC=F", "Gold Spot / Futures (COMEX - XAU/USD)", "COMEX"),
        ("GLD", "SPDR Gold Shares (US ETF)", "NYSEArca"),
        ("GOLDBEES.NS", "Nippon India ETF Gold BeES", "NSE"),
    ],
    "GC=F": [("GC=F", "Gold Spot / Futures (COMEX - XAU/USD)", "COMEX")],
    "GLD": [("GLD", "SPDR Gold Shares (US ETF)", "NYSEArca")],
    "GOLDBEES": [
        ("GOLDBEES.NS", "Nippon India ETF Gold BeES", "NSE"),
        ("GOLDBEES.BO", "Nippon India ETF Gold BeES", "BSE"),
    ],
    "GOLD BEES": [
        ("GOLDBEES.NS", "Nippon India ETF Gold BeES", "NSE"),
        ("GOLDBEES.BO", "Nippon India ETF Gold BeES", "BSE"),
    ],
    "XAG": [
        ("SI=F", "Silver Spot / Futures (COMEX - XAG/USD)", "COMEX"),
        ("SILVERBEES.NS", "Nippon India Silver ETF", "NSE"),
    ],
    "XAGUSD": [
        ("SI=F", "Silver Spot / Futures (COMEX - XAG/USD)", "COMEX"),
        ("SILVERBEES.NS", "Nippon India Silver ETF", "NSE"),
    ],
    "XAG/USD": [
        ("SI=F", "Silver Spot / Futures (COMEX - XAG/USD)", "COMEX"),
        ("SILVERBEES.NS", "Nippon India Silver ETF", "NSE"),
    ],
    "SPOT SILVER": [
        ("SI=F", "Silver Spot / Futures (COMEX - XAG/USD)", "COMEX"),
        ("SILVERBEES.NS", "Nippon India Silver ETF", "NSE"),
    ],
    "SILVER": [
        ("SI=F", "Silver Futures (COMEX)", "COMEX"),
        ("SILVERBEES.NS", "Nippon India Silver ETF", "NSE"),
        ("SILVERBEES.BO", "Nippon India Silver ETF", "BSE"),
    ],
    "SILVER SPOT": [
        ("SI=F", "Silver Futures (COMEX)", "COMEX"),
        ("SILVERBEES.NS", "Nippon India Silver ETF", "NSE"),
        ("SILVERBEES.BO", "Nippon India Silver ETF", "BSE"),
    ],
    "SILVER BEES": [
        ("SILVERBEES.NS", "Nippon India Silver ETF", "NSE"),
        ("SILVERBEES.BO", "Nippon India Silver ETF", "BSE"),
    ],
    "SILVERBEES": [
        ("SILVERBEES.NS", "Nippon India Silver ETF", "NSE"),
        ("SILVERBEES.BO", "Nippon India Silver ETF", "BSE"),
    ],
    "SILVERBEES.NS": [
        ("SILVERBEES.NS", "Nippon India Silver ETF", "NSE"),
        ("SILVERBEES.BO", "Nippon India Silver ETF", "BSE"),
    ],
    "NIPPON INDIA SILVER ETF": [
        ("SILVERBEES.NS", "Nippon India Silver ETF", "NSE"),
        ("SILVERBEES.BO", "Nippon India Silver ETF", "BSE"),
    ],
    "NIPPON INDIA SILVER": [
        ("SILVERBEES.NS", "Nippon India Silver ETF", "NSE"),
        ("SILVERBEES.BO", "Nippon India Silver ETF", "BSE"),
    ],
    "NIPPON INDIA": [
        ("GOLDBEES.NS", "Nippon India ETF Gold BeES", "NSE"),
        ("GOLDBEES.BO", "Nippon India ETF Gold BeES", "BSE"),
        ("SILVERBEES.NS", "Nippon India Silver ETF", "NSE"),
        ("SILVERBEES.BO", "Nippon India Silver ETF", "BSE"),
        ("INDNIPPON.NS", "India Nippon Electricals Limited", "NSE"),
    ],
    "SI=F": [("SI=F", "Silver Futures (COMEX)", "COMEX")],
    "CRUDE OIL": [
        ("CL=F", "Crude Oil WTI Futures", "NYMEX"),
        ("BZ=F", "Brent Crude Oil Futures", "ICE"),
    ],
    "CRUDE": [("CL=F", "Crude Oil WTI Futures", "NYMEX")],
    "OIL": [("CL=F", "Crude Oil WTI Futures", "NYMEX")],
    "NATURAL GAS": [("NG=F", "Natural Gas Futures", "NYMEX")],
    "COPPER": [("HG=F", "Copper Futures", "COMEX")],
    "NIFTY": [("^NSEI", "NIFTY 50 Index", "NSE")],
    "NIFTY 50": [("^NSEI", "NIFTY 50 Index", "NSE")],
    "BANK NIFTY": [("^NSEBANK", "NIFTY Bank Index", "NSE")],
    "BANKNIFTY": [("^NSEBANK", "NIFTY Bank Index", "NSE")],
    "SENSEX": [("^BSESN", "BSE SENSEX 30 Index", "BSE")],
}

# --- 2,634 Official NSE Listed Stocks Master Database ---
NSE_STOCKS_PATH = os.path.join(os.path.dirname(__file__), "nse_stocks.json")
NSE_STOCKS: Dict[str, str] = {}
NSE_NORMALIZED_INDEX: Dict[str, Tuple[str, str]] = {}

def _normalize_company_name(t: str) -> str:
    # Remove dots, dashes, slashes, commas, parentheses
    t = re.sub(r'[\.,\-_/\(\)]', ' ', t)
    # Collapse single-letter spaces like 'M M ' -> 'MM '
    t = re.sub(r'\b([A-Za-z])\s+([A-Za-z])\b', r'\1\2', t)
    return ' '.join(t.upper().split())

def _load_nse_master():
    global NSE_STOCKS, NSE_NORMALIZED_INDEX
    if not os.path.exists(NSE_STOCKS_PATH):
        return
    try:
        with open(NSE_STOCKS_PATH, "r", encoding="utf-8") as f:
            NSE_STOCKS = json.load(f)
        for sym, name in NSE_STOCKS.items():
            clean_sym = sym.upper().strip()
            norm_name = _normalize_company_name(name)
            base_name = re.sub(r'\b(LIMITED|LTD|PVT|PRIVATE|CORP|CORPORATION|INDIA|ENTERPRISES|INDUSTRIES)\b', '', norm_name).strip()
            NSE_NORMALIZED_INDEX[clean_sym] = (clean_sym, name)
            NSE_NORMALIZED_INDEX[norm_name] = (clean_sym, name)
            if base_name and base_name != norm_name:
                NSE_NORMALIZED_INDEX[base_name] = (clean_sym, name)
    except Exception as e:
        logger.warning(f"Could not load NSE stocks master: {e}")

_load_nse_master()

def match_nse_stock(query: str) -> Optional[Tuple[str, str]]:
    """Match any query against all official NSE stocks & ETFs under ANY condition."""
    if not query:
        return None
    q = query.strip().upper()
    preferred_exch = "NS"
    has_explicit_suffix = False
    if q.endswith(".BO") or q.endswith(".BSE"):
        preferred_exch = "BO"
        q = re.sub(r'\.(BO|BSE)$', '', q).strip()
        has_explicit_suffix = True
    elif q.endswith(".NS") or q.endswith(".NSE"):
        preferred_exch = "NS"
        q = re.sub(r'\.(NS|NSE)$', '', q).strip()
        has_explicit_suffix = True

    # 1. Direct ticker check
    if q in NSE_STOCKS:
        return f"{q}.{preferred_exch}", NSE_STOCKS[q]

    # 1b. Strict alpha typo recovery for direct tickers (e.g. MANAPURAM.NS -> MANAPPURAM.NS)
    if len(q) >= 6 and q.isalpha():
        close_syms = difflib.get_close_matches(q, NSE_STOCKS.keys(), n=1, cutoff=0.88)
        if close_syms:
            best_sym = close_syms[0]
            return f"{best_sym}.{preferred_exch}", NSE_STOCKS[best_sym]

    # If the input was an explicit ticker (no spaces) with an explicit suffix (e.g. NEWCO.NS),
    # and it was not found as a known alias or close symbol typo, do NOT fuzzy-match to unrelated names!
    if has_explicit_suffix and " " not in query.strip():
        return None

    # 2. Normalized exact lookup
    norm_q = _normalize_company_name(q)
    base_q = re.sub(r'\b(LIMITED|LTD|PVT|PRIVATE|CORP|CORPORATION|INDIA|ENTERPRISES|INDUSTRIES)\b', '', norm_q).strip()

    if norm_q in NSE_NORMALIZED_INDEX:
        sym, name = NSE_NORMALIZED_INDEX[norm_q]
        return f"{sym}.{preferred_exch}", name
    if base_q and base_q in NSE_NORMALIZED_INDEX:
        sym, name = NSE_NORMALIZED_INDEX[base_q]
        return f"{sym}.{preferred_exch}", name

    # 3. Substring matching: user query must be contained IN the company name!
    # (Never match if a 3-letter ticker like 'SIL' happens to be a substring of 'SILVER'!)
    matches = []
    query_tokens = [w for w in norm_q.split() if len(w) >= 2]
    for sym, name in NSE_STOCKS.items():
        norm_name = _normalize_company_name(name)
        if base_q and len(base_q) >= 3 and base_q in norm_name:
            matches.append((sym, name, len(norm_name)))
        elif norm_q and len(norm_q) >= 3 and norm_q in norm_name:
            matches.append((sym, name, len(norm_name)))
        elif query_tokens and len(query_tokens) >= 2 and all(w in norm_name for w in query_tokens):
            matches.append((sym, name, len(norm_name)))

    if matches:
        matches.sort(key=lambda x: x[2])
        sym, name, _ = matches[0]
        return f"{sym}.{preferred_exch}", name

    # 4. Close company-name / ticker typo match for searches without exact substring (e.g. MANAPURAM, INFOSIS)
    lookup_q = base_q or norm_q
    if len(lookup_q) >= 6:
        close_names = difflib.get_close_matches(lookup_q, NSE_NORMALIZED_INDEX.keys(), n=1, cutoff=0.82)
        if close_names:
            sym, name = NSE_NORMALIZED_INDEX[close_names[0]]
            return f"{sym}.{preferred_exch}", name

    return None

def resolve_canonical_symbol(symbol: str) -> str:
    """
    Resolves informal commodity names, index phrases, or company names
    with spaces/suffixes to valid exchange ticker symbols.
    Supports all 2,634 NSE listed stocks under ANY condition.
    """
    if not symbol:
        return symbol
    cleaned = symbol.strip()
    upper = cleaned.upper()

    COMMODITY_MAP = {
        "GOLD SPOT US DOLLAR": "GC=F",
        "GOLD SPOT": "GC=F",
        "GOLD": "GC=F",
        "XAU": "GC=F",
        "XAUUSD": "GC=F",
        "XAU/USD": "GC=F",
        "XAU-USD": "GC=F",
        "XAU USD": "GC=F",
        "XAU/USD (SPOT GOLD)": "GC=F",
        "XAU/USD (SPOT)": "GC=F",
        "SPOT GOLD": "GC=F",
        "GOLD (SPOT)": "GC=F",
        "GOLD SPOT USD": "GC=F",
        "GOLD (XAU/USD)": "GC=F",
        "XAUUSD=X": "GC=F",
        "XAU=X": "GC=F",
        "GOLD FUTURES": "GC=F",
        "COMEX GOLD": "GC=F",
        "GOLD BEES": "GOLDBEES.NS",
        "GOLDBEES": "GOLDBEES.NS",
        "GOLDBEES.NS": "GOLDBEES.NS",
        "GOLDBEES.BO": "GOLDBEES.BO",
        "SILVER BEES": "SILVERBEES.NS",
        "SILVERBEES": "SILVERBEES.NS",
        "SILVERBEES.NS": "SILVERBEES.NS",
        "SILVERBEES.BO": "SILVERBEES.BO",
        "NIPPON INDIA SILVER ETF": "SILVERBEES.NS",
        "NIPPON INDIA SILVER": "SILVERBEES.NS",
        "NIPPON INDIA ETF GOLD BEES": "GOLDBEES.NS",
        "NIPPON INDIA GOLD BEES": "GOLDBEES.NS",
        "NIPPON INDIA": "GOLDBEES.NS",
        "NIFTYBEES": "NIFTYBEES.NS",
        "NIFTYBEES.NS": "NIFTYBEES.NS",
        "BANKBEES": "BANKBEES.NS",
        "BANKBEES.NS": "BANKBEES.NS",
        "SILVER": "SI=F",
        "SILVER SPOT": "SI=F",
        "SILVER FUTURES": "SI=F",
        "XAG": "SI=F",
        "XAGUSD": "SI=F",
        "XAG/USD": "SI=F",
        "XAG-USD": "SI=F",
        "SPOT SILVER": "SI=F",
        "SILVER (SPOT)": "SI=F",
        "CRUDE OIL": "CL=F",
        "CRUDE": "CL=F",
        "OIL": "CL=F",
        "WTI": "CL=F",
        "BRENT": "BZ=F",
        "NATURAL GAS": "NG=F",
        "COPPER": "HG=F",
        "NIFTY": "^NSEI",
        "NIFTY 50": "^NSEI",
        "NIFTY50": "^NSEI",
        "BANK NIFTY": "^NSEBANK",
        "BANKNIFTY": "^NSEBANK",
        "SENSEX": "^BSESN",
        "S&P 500": "^GSPC",
        "SP500": "^GSPC",
        "NASDAQ": "^IXIC",
        "DOW": "^DJI",
    }
    if upper in COMMODITY_MAP:
        return COMMODITY_MAP[upper]

    # Normalize punctuation and fuzzy match precious metals/commodities
    norm_upper = re.sub(r'[()\-_/]', ' ', upper)
    norm_words = norm_upper.split()
    if "XAU" in norm_words or ("SPOT" in norm_words and "GOLD" in norm_words) or ("GOLD" in norm_words and "SPOT" in norm_words) or "XAUUSD" in upper:
        return "GC=F"
    if "XAG" in norm_words or ("SPOT" in norm_words and "SILVER" in norm_words) or ("SILVER" in norm_words and "SPOT" in norm_words) or "XAGUSD" in upper:
        return "SI=F"

    if upper in COMMON_COMPANIES and COMMON_COMPANIES[upper]:
        return COMMON_COMPANIES[upper][0][0]

    # Match against all 2,634 official NSE stocks under ANY condition
    nse_match = match_nse_stock(cleaned)
    if nse_match:
        return nse_match[0]

    # If symbol contains spaces, it's not a valid Yahoo ticker -> attempt resolution
    if " " in cleaned:
        results = search_company_by_name(cleaned, max_results=1)
        if results:
            return results[0]["symbol"]

    return cleaned

def search_company_by_name(query: str, max_results: int = 8) -> List[Dict[str, Any]]:
    """
    Search for companies and stocks by company name or ticker symbol.
    Uses sub-millisecond local dictionary for common stocks with live Yahoo fallback.
    """
    if not query or len(query.strip()) < 1:
        return []

    clean_query = query.strip()
    upper_query = clean_query.upper()
    results = []
    seen_symbols = set()

    # Instant precious metals & currency shortcut
    if "XAU" in upper_query or "SPOT GOLD" in upper_query or ("GOLD" in upper_query and "SPOT" in upper_query):
        seen_symbols.add("GC=F")
        results.append({
            "symbol": "GC=F",
            "name": "Gold Spot / Futures (COMEX - XAU/USD)",
            "exchange": "COMEX",
            "type": "Commodity",
            "label": "Gold Spot / Futures (COMEX - XAU/USD) (GC=F) — COMEX [$]"
        })
    elif "XAG" in upper_query or "SPOT SILVER" in upper_query or ("SILVER" in upper_query and "SPOT" in upper_query):
        seen_symbols.add("SI=F")
        results.append({
            "symbol": "SI=F",
            "name": "Silver Spot / Futures (COMEX - XAG/USD)",
            "exchange": "COMEX",
            "type": "Commodity",
            "label": "Silver Spot / Futures (COMEX - XAG/USD) (SI=F) — COMEX [$]"
        })

    # Instant 2,634 Official NSE Equities Master Lookup
    nse_direct = match_nse_stock(clean_query)
    if nse_direct:
        sym_full, name = nse_direct
        base_sym = sym_full.split(".")[0]
        for ex, sfx in [("NSE", ".NS"), ("BSE", ".BO")]:
            full_sym = f"{base_sym}{sfx}"
            if full_sym not in seen_symbols:
                seen_symbols.add(full_sym)
                results.append({
                    "symbol": full_sym,
                    "name": name,
                    "exchange": ex,
                    "type": "Equity",
                    "label": f"{name} ({full_sym}) — {ex} [₹]"
                })

    # Step 1: Instant local dictionary exact / prefix matching (0.0001 ms)
    # Check direct ticker match
    for key, items in COMMON_COMPANIES.items():
        for sym, name, ex in items:
            sym_clean = sym.split(".")[0].upper()
            if upper_query == sym.upper() or upper_query == sym_clean:
                if sym not in seen_symbols:
                    seen_symbols.add(sym)
                    curr_sym = get_currency_symbol("", sym)
                    results.append({
                        "symbol": sym,
                        "name": name,
                        "exchange": ex,
                        "type": "Equity",
                        "label": f"{name} ({sym}) — {ex} [{curr_sym}]"
                    })

    # Step 2: Instant company name lookup (0.0001 ms)
    query_words = [w for w in upper_query.split() if len(w) > 1]
    for key, items in COMMON_COMPANIES.items():
        key_matched = (upper_query in key or key in upper_query)
        for sym, name, ex in items:
            name_upper = name.upper()
            name_matched = (upper_query in name_upper) or (query_words and all(w in name_upper or w in key for w in query_words))
            if key_matched or name_matched:
                if sym not in seen_symbols:
                    seen_symbols.add(sym)
                    curr_sym = get_currency_symbol("", sym)
                    results.append({
                        "symbol": sym,
                        "name": name,
                        "exchange": ex,
                        "type": "Equity",
                        "label": f"{name} ({sym}) — {ex} [{curr_sym}]"
                    })

    # Automatically ensure both NSE and BSE counterparts appear for Indian stocks
    indian_counterparts = []
    for r in list(results):
        sym = r.get("symbol", "")
        if sym.endswith(".NS"):
            bse_sym = sym[:-3] + ".BO"
            if bse_sym not in seen_symbols:
                seen_symbols.add(bse_sym)
                indian_counterparts.append({
                    "symbol": bse_sym,
                    "name": r["name"],
                    "exchange": "BSE",
                    "type": "Equity",
                    "label": f"{r['name']} ({bse_sym}) — BSE [₹]"
                })
        elif sym.endswith(".BO"):
            nse_sym = sym[:-3] + ".NS"
            if nse_sym not in seen_symbols:
                seen_symbols.add(nse_sym)
                indian_counterparts.append({
                    "symbol": nse_sym,
                    "name": r["name"],
                    "exchange": "NSE",
                    "type": "Equity",
                    "label": f"{r['name']} ({nse_sym}) — NSE [₹]"
                })
    results.extend(indian_counterparts)

    # If exact local match found, return immediately without network overhead
    if len(results) >= 1:
        if upper_query in COMMON_COMPANIES or any(r["symbol"] == upper_query for r in results):
            return results[:max_results]
        if len(results) >= 2:
            return results[:max_results]

    # Step 3: Live online lookup for other global companies via yfinance Search
    try:
        import yfinance as yf
        search_res = yf.Search(clean_query, max_results=max_results)
        quotes = getattr(search_res, "quotes", []) or []

        for item in quotes:
            symbol = item.get("symbol")
            if not symbol or symbol in seen_symbols:
                continue

            quote_type = item.get("typeDisp") or item.get("quoteType") or ""
            if quote_type.upper() not in ["EQUITY", "ETF", ""]:
                continue

            seen_symbols.add(symbol)
            name = item.get("longname") or item.get("shortname") or symbol
            exchange = item.get("exchDisp") or item.get("exchange") or "Exchange"
            curr_sym = get_currency_symbol("", symbol)

            results.append({
                "symbol": symbol,
                "name": name,
                "exchange": exchange,
                "type": quote_type or "Equity",
                "label": f"{name} ({symbol}) — {exchange} [{curr_sym}]"
            })

    except Exception as e:
        logger.warning(f"yf.Search failed for '{clean_query}': {e}")

    # Fallback to direct Yahoo search API if still empty
    if not results:
        try:
            import requests
            headers = {"User-Agent": "Mozilla/5.0"}
            url = f"https://query2.finance.yahoo.com/v1/finance/search?q={clean_query}&quotesCount={max_results}&newsCount=0"
            resp = requests.get(url, headers=headers, timeout=3)
            if resp.status_code == 200:
                data = resp.json()
                for item in data.get("quotes", []):
                    sym = item.get("symbol")
                    if sym and sym not in seen_symbols:
                        seen_symbols.add(sym)
                        n = item.get("longname") or item.get("shortname") or sym
                        ex = item.get("exchDisp") or item.get("exchange") or "Exchange"
                        curr_sym = get_currency_symbol("", sym)
                        results.append({
                            "symbol": sym,
                            "name": n,
                            "exchange": ex,
                            "type": item.get("quoteType", "Equity"),
                            "label": f"{n} ({sym}) — {ex} [{curr_sym}]"
                        })
        except Exception as e:
            logger.error(f"Fallback search request failed: {e}")

    # Final fallback: If query looks like a valid ticker symbol (MUST NOT contain spaces), allow direct lookup
    if not results and " " not in clean_query and (clean_query.isalnum() or "." in clean_query):
        curr_sym = get_currency_symbol("", upper_query)
        results.append({
            "symbol": upper_query,
            "name": upper_query,
            "exchange": "Custom Symbol",
            "type": "Equity",
            "label": f"{upper_query} (Direct Listing) [{curr_sym}]"
        })

    # Ensure Indian counterparts exist in final results
    for r in list(results):
        sym = r.get("symbol", "")
        if sym.endswith(".NS"):
            bse_sym = sym[:-3] + ".BO"
            if bse_sym not in seen_symbols:
                seen_symbols.add(bse_sym)
                results.append({
                    "symbol": bse_sym,
                    "name": r["name"],
                    "exchange": "BSE",
                    "type": "Equity",
                    "label": f"{r['name']} ({bse_sym}) — BSE [₹]"
                })
        elif sym.endswith(".BO"):
            nse_sym = sym[:-3] + ".NS"
            if nse_sym not in seen_symbols:
                seen_symbols.add(nse_sym)
                results.append({
                    "symbol": nse_sym,
                    "name": r["name"],
                    "exchange": "NSE",
                    "type": "Equity",
                    "label": f"{r['name']} ({nse_sym}) — NSE [₹]"
                })

    return results[:max_results]
