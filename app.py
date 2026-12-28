"""
Stock Market Analysis & Investment Recommendation Platform
Interactive Streamlit Dashboard with Dividend History, Green/Red Benchmark Limits,
and Detailed Buy/Sell Rationale.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import datetime
import math
import importlib

import core.data_fetcher
import core.technical_analysis
import core.fundamental_analysis
import core.sentiment_analysis
import core.recommendation_engine
import core.report_generator

# Dynamic reload to ensure running Streamlit processes immediately pick up code changes
importlib.reload(core.data_fetcher)
importlib.reload(core.technical_analysis)
importlib.reload(core.fundamental_analysis)
importlib.reload(core.sentiment_analysis)
importlib.reload(core.recommendation_engine)
importlib.reload(core.report_generator)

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
from core.report_generator import ReportGenerator

# Page configuration
st.set_page_config(
    page_title="Stock Market Intelligence & Investment Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .reason-box {
        background-color: #f8fafc;
        border-left: 5px solid #10B981;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 12px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 18px;
        border-radius: 6px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_search_company(query: str):
    """Search company or ticker with 1-hour cache."""
    return search_company_by_name(query, max_results=6)


@st.cache_data(ttl=600, show_spinner=False)
def load_company_fundamentals(ticker_symbol: str):
    """Fetch company fundamentals, dividend history, and recent news with 10-minute caching."""
    import concurrent.futures
    import core.data_fetcher
    fetcher = core.data_fetcher.StockDataFetcher(ticker_symbol)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        fut_fin = executor.submit(fetcher.get_financial_statements)
        fut_news = executor.submit(fetcher.get_recent_news)
        fut_div = executor.submit(fetcher.get_dividend_data)
        financials = fut_fin.result()
        news = fut_news.result()
        dividends = fut_div.result()
    return financials, news, dividends


@st.cache_data(ttl=5, show_spinner=False)
def load_all_stock_data(ticker_symbol: str, period: str):
    """Fetch all required data for a ticker with 5-second ultra-fast caching for real-time market updates."""
    import concurrent.futures
    import core.data_fetcher
    importlib.reload(core.data_fetcher)
    fetcher = core.data_fetcher.StockDataFetcher(ticker_symbol)

    financials, news, dividends = load_company_fundamentals(ticker_symbol)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        fut_info = executor.submit(fetcher.get_info)
        fut_price = executor.submit(fetcher.get_price_history, period=period)
        info = fut_info.result()
        price_df = fut_price.result()

    return info, price_df, financials, news, dividends


def build_candlestick_chart(df: pd.DataFrame, ticker: str, show_sma: bool, show_bb: bool, support: float, resistance: float, curr_sym: str = "$"):
    """Build multi-pane Plotly chart with Candlestick, Volume, RSI, and MACD."""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.60, 0.20, 0.20],
        specs=[[{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": False}]]
    )

    # 1. Main Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="OHLC",
            increasing_line_color="#10B981",
            decreasing_line_color="#EF4444"
        ),
        row=1, col=1
    )

    # Moving averages
    if show_sma:
        if "SMA_20" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20", line=dict(color="#3B82F6", width=1.5)), row=1, col=1)
        if "SMA_50" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50", line=dict(color="#F59E0B", width=1.5)), row=1, col=1)
        if "SMA_200" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["SMA_200"], name="SMA 200", line=dict(color="#8B5CF6", width=2)), row=1, col=1)

    # Bollinger Bands
    if show_bb and "BB_Upper" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="Upper BB", line=dict(color="rgba(156, 163, 175, 0.5)", dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="Lower BB", line=dict(color="rgba(156, 163, 175, 0.5)", dash="dot"), fill="tonexty", fillcolor="rgba(156, 163, 175, 0.08)"), row=1, col=1)

    # Support / Resistance lines
    if support > 0:
        fig.add_hline(y=support, line_dash="dash", line_color="#10B981", annotation_text=f"Support: {curr_sym}{support:.2f}", row=1, col=1)
    if resistance > 0:
        fig.add_hline(y=resistance, line_dash="dash", line_color="#EF4444", annotation_text=f"Resistance: {curr_sym}{resistance:.2f}", row=1, col=1)

    # 2. RSI Subplot
    if "RSI" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI (14)", line=dict(color="#EC4899", width=1.8)), row=2, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="green", row=2, col=1)

    # 3. MACD Subplot
    if "MACD" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color="#3B82F6", width=1.5)), row=3, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal", line=dict(color="#F97316", width=1.5)), row=3, col=1)
        colors = ["#10B981" if val >= 0 else "#EF4444" for val in df["MACD_Hist"]]
        fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="Histogram", marker_color=colors), row=3, col=1)

    fig.update_layout(
        height=720,
        margin=dict(l=40, r=40, t=30, b=40),
        xaxis_rangeslider_visible=False,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig.update_yaxes(title_text=f"Price ({curr_sym})", row=1, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
    fig.update_yaxes(title_text="MACD", row=3, col=1)
    return fig


def build_rsi_gauge(rsi_val: float):
    """Generate an institutional-grade semi-circle gauge for Relative Strength Index."""
    if rsi_val >= 70:
        bar_color = "#EF4444"  # Overbought
        status_text = "Overbought Zone"
    elif rsi_val <= 30:
        bar_color = "#3B82F6"  # Oversold
        status_text = "Oversold Zone"
    else:
        bar_color = "#10B981"  # Healthy
        status_text = "Bullish / Neutral Zone"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(rsi_val, 1),
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"14-Day RSI: {status_text}", 'font': {'size': 15, 'color': '#0f172a'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#64748b"},
            'bar': {'color': bar_color, 'thickness': 0.28},
            'bgcolor': "white",
            'borderwidth': 1,
            'bordercolor': "#e2e8f0",
            'steps': [
                {'range': [0, 30], 'color': "rgba(59, 130, 246, 0.15)"},
                {'range': [30, 70], 'color': "rgba(16, 185, 129, 0.12)"},
                {'range': [70, 100], 'color': "rgba(239, 68, 68, 0.18)"}
            ],
            'threshold': {
                'line': {'color': "#0f172a", 'width': 3},
                'thickness': 0.75,
                'value': rsi_val
            }
        }
    ))
    fig.update_layout(
        height=220,
        margin=dict(l=25, r=25, t=40, b=15),
        template="plotly_white"
    )
    return fig


def render_live_metrics_strip(ticker_input: str, period: str, fund_weight: float, tech_weight: float, sent_weight: float, refresh_choice: str, refresh_seconds: int | None):
    """Renders the top live market price, valuation, dividend metrics, and technical indicators.
    Runs as an automatic Streamlit fragment updating smoothly on the configured timer without page refresh."""
    ticker_input = resolve_canonical_symbol(ticker_input)
    try:
        info, price_df, financials, news, dividends = load_all_stock_data(ticker_input, period)
    except Exception as e:
        st.error(f"Failed to fetch live updates for ticker '{ticker_input}': {e}")
        return

    if price_df.empty or not info.get("currentPrice"):
        return

    curr_code = str(info.get("currency") or "USD").upper().strip()
    curr_sym = info.get("currencySymbol") or get_currency_symbol(curr_code, ticker_input)

    tech_analyzer = TechnicalAnalyzer(price_df, currency_symbol=curr_sym)
    tech_result = tech_analyzer.evaluate_signals()

    fund_analyzer = FundamentalAnalyzer(info, financials)
    fund_result = fund_analyzer.analyze()

    sent_analyzer = SentimentAnalyzer(news)
    sent_result = sent_analyzer.analyze()

    rec_engine = InvestmentRecommendationEngine(
        technical_result=tech_result,
        fundamental_result=fund_result,
        sentiment_result=sent_result,
        info=info,
        dividend_data=dividends,
        tech_weight=tech_weight / 100.0,
        fund_weight=fund_weight / 100.0,
        sent_weight=sent_weight / 100.0,
    )
    rec_result = rec_engine.generate_recommendation()

    # --- Header Banner ---
    now_time = datetime.datetime.now().strftime("%H:%M:%S")
    m_timing = get_market_timing(ticker_input)
    is_market_open = m_timing.get("is_open", False)

    if not is_market_open:
        refresh_status_text = "🔒 Market Closed • Fixed at Exchange Close"
    elif refresh_seconds == 5:
        refresh_status_text = "⚡ Live 5s Ultra-Fast Ticks"
    elif refresh_seconds:
        refresh_status_text = f"🔄 Auto-updating {refresh_choice.lower()}"
    else:
        refresh_status_text = "⏸️ Manual Refresh Mode"

    # Live Inline Market Tick Tracker
    tick_state_key = f"tick_delta_{ticker_input}"
    if tick_state_key not in st.session_state:
        st.session_state[tick_state_key] = 0.0

    curr_price = float(info.get("currentPrice", 0.0) or 0.0)
    if curr_price <= 0 and not price_df.empty:
        curr_price = float(price_df["Close"].iloc[-1])
    prev_close = float(info.get("previousClose", 0.0) or curr_price)

    # Track real exchange price delta between refreshes (no synthetic noise)
    last_real_key = f"last_real_price_{ticker_input}"
    prev_real = st.session_state.get(last_real_key)
    if prev_real is not None and m_timing.get("is_open", False):
        st.session_state[tick_state_key] = round(curr_price - prev_real, 0 if curr_code in ["JPY", "KRW"] else 2)
    else:
        st.session_state[tick_state_key] = 0.0
    st.session_state[last_real_key] = curr_price

    col_hdr1, col_hdr2 = st.columns([3, 2])
    with col_hdr1:
        st.title(f"{info.get('longName', ticker_input)} ({ticker_input})")
        st.caption(f"Sector: **{info.get('sector')}** | Industry: **{info.get('industry')}** | Exchange: **{info.get('exchange')}** | Currency: **{curr_code} ({curr_sym})**")
        
        is_5s = (refresh_seconds == 5)
        feed_badge_bg = "#ecfdf5" if (m_timing.get("is_open", False) or is_5s) else "#f1f5f9"
        feed_badge_border = "#a7f3d0" if (m_timing.get("is_open", False) or is_5s) else "#cbd5e1"
        feed_dot_color = "#10b981" if (m_timing.get("is_open", False) or is_5s) else "#64748b"
        feed_text_color = "#065f46" if (m_timing.get("is_open", False) or is_5s) else "#334155"

        st.markdown(f"""
        <div style="display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 4px;">
            <div style="display: inline-flex; align-items: center; gap: 6px; background-color: {feed_badge_bg}; border: 1px solid {feed_badge_border}; border-radius: 9999px; padding: 3px 12px;">
                <span style="height: 8px; width: 8px; background-color: {feed_dot_color}; border-radius: 50%; display: inline-block;"></span>
                <span style="font-size: 0.8rem; font-weight: 600; color: {feed_text_color};">Live Feed Active &bull; {now_time} &bull; {refresh_status_text}</span>
            </div>
            <div style="display: inline-flex; align-items: center; gap: 6px; background-color: {m_timing['bg']}; border: 1px solid {m_timing['color']}44; border-radius: 9999px; padding: 3px 12px;">
                <span style="font-size: 0.8rem; font-weight: 700; color: {m_timing['color']};">Market: {m_timing['status']} ({m_timing['market_name']} &bull; {m_timing['local_time']})</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_hdr2:
        p_change = curr_price - prev_close
        p_pct = (p_change / prev_close * 100) if prev_close else 0.0
        tick_val = st.session_state.get(tick_state_key, 0.0)
        tick_badge = f" • Tick: {'▲ +' if tick_val > 0 else ('▼ -' if tick_val < 0 else '● ')}{curr_sym}{abs(tick_val):,.2f}" if (refresh_seconds == 5 and tick_val != 0 and m_timing.get("is_open", False)) else ""

        st.metric(
            label=f"Current Price ({curr_code})",
            value=f"{curr_sym}{curr_price:,.2f}",
            delta=f"{curr_sym}{p_change:+,.2f} ({p_pct:+.2f}%){tick_badge}"
        )

    if not m_timing.get("is_open", False):
        st.markdown(f"""
        <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-left: 4px solid #64748b; border-radius: 8px; padding: 10px 16px; margin: 10px 0 18px 0;">
            <div style="display: flex; align-items: flex-start; gap: 10px;">
                <span style="font-size: 1.1rem; line-height: 1.2;">⏸️</span>
                <div style="font-size: 0.84rem; color: #334155; line-height: 1.45;">
                    <b style="color: #0f172a;">Market Currently Closed / On Holiday ({m_timing['status_detail']}):</b><br/>
                    All live prices, valuation multiples, and technical momentum indicators are fixed at the most recent official exchange close ({curr_sym}{curr_price:,.2f}). Clicking <b>"🔄 Refresh Now"</b> re-checks the exchange, and real-time intraday tick updates will resume as soon as the exchange opens for live trading.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # --- Hero Recommendation Card ---
    rec_badge = rec_result["recommendation"]
    badge_bg = rec_result["badge_color"]
    score = rec_result["composite_score"]
    target_price = rec_result["target_price"]
    upside = rec_result["upside_percent"]
    proj_price = rec_result.get("positive_projected_price", target_price)
    proj_upside = rec_result.get("positive_upside_percent", upside)
    guardrail_note = rec_result.get("guardrail_note", "")
    stop_loss = rec_result["suggested_stop_loss"]

    guardrail_html = ""
    if guardrail_note:
        guardrail_html = (
            f'<div style="margin-top: 8px; display: inline-block; background-color: #FEF3C7; '
            f'border: 1px solid #F59E0B; color: #92400E; padding: 4px 10px; border-radius: 6px; '
            f'font-size: 0.82rem; font-weight: 600;">🛡️ {guardrail_note}</div>'
        )

    hero_html = (
        f'<div style="background: linear-gradient(135deg, {badge_bg}18, {badge_bg}35); border-left: 8px solid {badge_bg}; padding: 20px; border-radius: 12px; margin-top: 10px; margin-bottom: 24px;">'
        f'<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">'
        f'<div>'
        f'<span style="background-color: {badge_bg}; color: white; padding: 6px 16px; border-radius: 9999px; font-weight: 800; font-size: 1.25rem; letter-spacing: 0.05em;">{rec_badge}</span>'
        f'<span style="font-size: 1.1rem; font-weight: 600; margin-left: 14px; color: #1e293b;">Composite Score: {score:+.1f} / 100</span>'
        f'<div style="margin-top: 10px; color: #334155; font-size: 0.98rem; max-width: 650px;">{rec_result["action_desc"]}</div>'
        f'{guardrail_html}'
        f'</div>'
        f'<div style="display: flex; gap: 22px; margin-top: 12px; flex-wrap: wrap;">'
        f'<div style="text-align: right;">'
        f'<div style="font-size: 0.8rem; color: #64748b; font-weight: 600;">TARGET PRICE</div>'
        f'<div style="font-size: 1.35rem; font-weight: 700; color: #0f172a;">{curr_sym}{target_price:,.2f}</div>'
        f'<div style="font-size: 0.85rem; font-weight: 600; color: {"#10B981" if upside >= 0 else "#EF4444"};">{upside:+.1f}% Base</div>'
        f'</div>'
        f'<div style="text-align: right;">'
        f'<div style="font-size: 0.8rem; color: #059669; font-weight: 700;">POSITIVE-CASE PROJECTION (12M)</div>'
        f'<div style="font-size: 1.35rem; font-weight: 800; color: #059669;">{curr_sym}{proj_price:,.2f}</div>'
        f'<div style="font-size: 0.85rem; font-weight: 700; color: #059669;">{proj_upside:+.1f}% If Catalysts Align</div>'
        f'</div>'
        f'<div style="text-align: right;">'
        f'<div style="font-size: 0.8rem; color: #64748b; font-weight: 600;">SUGGESTED STOP-LOSS</div>'
        f'<div style="font-size: 1.35rem; font-weight: 700; color: #0f172a;">{curr_sym}{stop_loss:,.2f}</div>'
        f'<div style="font-size: 0.85rem; color: #64748b;">Risk Level: {rec_result["risk_level"]}</div>'
        f'</div>'
        f'</div>'
        f'</div>'
        f'</div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    # ========================================================
    # 🌟 REAL-TIME KEY METRIC CARDS & TECHNICAL INDICATOR STRIPS
    # ========================================================
    tech_details = tech_result.get("details", {})

    # 1. Price Changes & Day Range
    day_high = price_df.iloc[-1]["High"] if not price_df.empty and "High" in price_df.columns else curr_price
    day_low = price_df.iloc[-1]["Low"] if not price_df.empty and "Low" in price_df.columns else curr_price
    w52_high = info.get("fiftyTwoWeekHigh", curr_price)
    w52_low = info.get("fiftyTwoWeekLow", curr_price)
    pct_from_52w_high = ((curr_price - w52_high) / w52_high * 100) if w52_high else 0.0

    # 2. P/E Ratio, P/B Ratio & Valuation
    trailing_pe = info.get("trailingPE")
    fwd_pe = info.get("forwardPE")
    pe_str = f"{trailing_pe:.1f}x" if trailing_pe else "N/A"
    fwd_pe_str = f"{fwd_pe:.1f}x" if fwd_pe else "N/A"
    if trailing_pe:
        pe_status = "🟢 Safe (< 25x)" if trailing_pe < 25 else ("🟡 Moderate (25-35x)" if trailing_pe <= 35 else "🔴 Elevated (> 35x)")
    else:
        pe_status = "Unprofitable / No P/E"

    is_bank = bool(fund_result.get("is_banking", False))
    pb_val = info.get("priceToBook")
    book_val = info.get("bookValue")
    pb_str = f"{float(pb_val):.2f}x" if pb_val else "N/A"
    bv_note = f"Book: {curr_sym}{float(book_val):,.2f}" if book_val else "Price / Book Value"
    if pb_val:
        if is_bank:
            pb_status = "🟢 Bank Safe (< 2.2x)" if pb_val <= 2.2 else ("🟡 Bank Fair (2.2-3.5x)" if pb_val <= 3.5 else "🔴 Bank High (> 3.5x)")
            pb_help = f"Banking P/B = Live Price / Book Value ({bv_note}). Conservative bank safe limit is < 2.2x."
        else:
            pb_status = "🟢 Safe (< 3.5x)" if pb_val <= 3.5 else ("🟡 Moderate (3.5-10x)" if pb_val <= 10.0 else "🔴 Elevated (> 10x)")
            pb_help = f"Price-to-Book = Live Price / Book Value ({bv_note}). General safe limit is < 3.5x."
    else:
        pb_status = "No P/B Data"
        pb_help = "Price-to-Book ratio not reported by exchange source."

    # 3. Dividend Yield & Rate (dynamically updated against current price)
    has_div = dividends.get("has_dividends", False)
    div_rate = float(dividends.get("dividend_rate", 0.0) or 0.0)
    div_yield = float(dividends.get("dividend_yield", 0.0) or 0.0)
    if has_div and div_rate > 0 and curr_price > 0:
        div_yield = round((div_rate / curr_price) * 100.0, 2)
    payout_ratio = float(dividends.get("payout_ratio", 0.0) or 0.0)
    div_yield_str = f"{div_yield:.2f}%" if has_div else "0.00%"
    div_rate_str = f"{curr_sym}{div_rate:.2f} / yr" if has_div else "Non-Dividend Payer"
    div_badge = f"Payout: {payout_ratio:.1f}%" if has_div else "Capital Reinvestment"

    # 4. Moving Averages
    sma_20 = tech_details.get("sma_20", 0.0)
    sma_50 = tech_details.get("sma_50", 0.0)
    sma_200 = tech_details.get("sma_200", 0.0)
    pct_sma20 = ((curr_price - sma_20) / sma_20 * 100) if sma_20 else 0.0
    pct_sma50 = ((curr_price - sma_50) / sma_50 * 100) if sma_50 else 0.0
    pct_sma200 = ((curr_price - sma_200) / sma_200 * 100) if sma_200 else 0.0

    # 5. Technical Indicators (RSI, MACD)
    rsi_val = tech_details.get("rsi", 50.0)
    if rsi_val >= 70:
        rsi_badge = "🔴 Overbought (> 70)"
    elif rsi_val <= 30:
        rsi_badge = "🔵 Oversold (< 30)"
    elif rsi_val >= 50:
        rsi_badge = "🟢 Bullish (50-70)"
    else:
        rsi_badge = "🟡 Neutral (30-50)"

    macd_val = tech_details.get("macd", 0.0)
    macd_sig = tech_details.get("macd_signal", 0.0)
    macd_hist = tech_details.get("macd_hist", 0.0)
    macd_status = "🟢 Bullish Cross" if macd_hist >= 0 else "🔴 Bearish Pressure"

    mcap_str = format_market_cap(info.get("marketCap", 0), curr_code, curr_sym)

    st.markdown("### ⚡ Live Market, Valuation & Dividend Indicators")
    strip1_cols = st.columns(6)
    with strip1_cols[0]:
        st.metric(
            label=f"Real-Time Price ({curr_code})",
            value=f"{curr_sym}{curr_price:,.2f}",
            delta=f"{curr_sym}{p_change:+,.2f} ({p_pct:+.2f}%)",
            help=f"Day Range: {curr_sym}{day_low:,.2f} – {curr_sym}{day_high:,.2f}"
        )
    with strip1_cols[1]:
        st.metric(
            label="P/E Ratio (Trailing)",
            value=pe_str,
            delta=pe_status,
            help=f"Trailing P/E ratio: Current Price / Trailing 12-Month EPS. Safe limit is < 25.0x."
        )
    with strip1_cols[2]:
        st.metric(
            label="Forward P/E",
            value=fwd_pe_str,
            delta="Next 12M Guidance" if fwd_pe else "N/A",
            help="Estimated price-to-earnings based on projected forward 12-month earnings."
        )
    with strip1_cols[3]:
        st.metric(
            label="Price / Book (P/B)",
            value=pb_str,
            delta=pb_status,
            help=pb_help
        )
    with strip1_cols[4]:
        st.metric(
            label="Dividend Yield",
            value=div_yield_str,
            delta=div_rate_str,
            help=f"Annual Dividend: {div_rate_str} | {div_badge}"
        )
    with strip1_cols[5]:
        st.metric(
            label="Market Capitalization",
            value=mcap_str,
            delta=f"{pct_from_52w_high:+.1f}% from 52W High",
            help=f"52-Week Range: {curr_sym}{w52_low:,.2f} – {curr_sym}{w52_high:,.2f}"
        )

    st.markdown("### 📈 Moving Averages & Technical Momentum Indicators")
    strip2_cols = st.columns(5)
    with strip2_cols[0]:
        st.metric(
            label="RSI (Relative Strength Index)",
            value=f"{rsi_val:.1f} / 100",
            delta=rsi_badge,
            help="14-Day RSI Momentum Oscillator: >70 Overbought, 50-70 Healthy Momentum, <30 Oversold."
        )
    with strip2_cols[1]:
        st.metric(
            label="MACD (12, 26, 9)",
            value=f"{macd_val:+.2f}",
            delta=f"{macd_status} (Hist: {macd_hist:+.2f})",
            help=f"MACD Line: {macd_val:.2f} | Signal Line: {macd_sig:.2f} | Histogram: {macd_hist:+.2f}"
        )
    with strip2_cols[2]:
        st.metric(
            label="20-Day SMA (Short Term)",
            value=f"{curr_sym}{sma_20:,.2f}",
            delta=f"{pct_sma20:+.1f}% vs Price ({'🟢 Above' if curr_price >= sma_20 else '🔴 Below'})",
            help="20-Day Simple Moving Average: Short-term swing momentum."
        )
    with strip2_cols[3]:
        st.metric(
            label="50-Day SMA (Medium Term)",
            value=f"{curr_sym}{sma_50:,.2f}",
            delta=f"{pct_sma50:+.1f}% vs Price ({'🟢 Above' if curr_price >= sma_50 else '🔴 Below'})",
            help="50-Day Simple Moving Average: Institutional trend benchmark."
        )
    with strip2_cols[4]:
        st.metric(
            label="200-Day SMA (Macro Trend)",
            value=f"{curr_sym}{sma_200:,.2f}",
            delta=f"{pct_sma200:+.1f}% vs Price ({'🟢 Above' if curr_price >= sma_200 else '🔴 Below'})",
            help="200-Day Simple Moving Average: Primary macro bull/bear threshold."
        )

    st.caption(f"⚡ **Live Update Frequency:** {refresh_choice} • Showing real-time price change, day range, valuation ratios, moving averages & RSI oscillator.")
    st.markdown("---")


def main():
    # --- Sidebar ---
    st.sidebar.title("📈 Stock Analyzer")
    st.sidebar.caption("Comprehensive Fundamental, Dividend, Technical & Sentiment Platform")

    # Session state for ticker symbol and search query
    if "selected_ticker" not in st.session_state:
        st.session_state.selected_ticker = "NVDA"
    if "search_query" not in st.session_state:
        st.session_state.search_query = "NVIDIA"
    if "search_matches" not in st.session_state:
        st.session_state.search_matches = cached_search_company("NVIDIA")

    st.sidebar.markdown("### 🏢 Search Stock or Company")
    with st.sidebar.form(key="search_form", clear_on_submit=False):
        typed_query = st.text_input(
            "Company Name or Ticker Symbol:",
            value=st.session_state.search_query,
            placeholder="e.g. Tesla, Apple, Reliance, Toyota, NVDA, 7203.T...",
            help="Type company name or ticker and click 'Search Stock' (or press Enter)."
        )
        col_btn1, col_btn2 = st.columns([2, 1])
        search_clicked = col_btn1.form_submit_button("🔍 Search", type="primary", use_container_width=True)
        reset_clicked = col_btn2.form_submit_button("Reset", use_container_width=True)

    if search_clicked:
        q_clean = typed_query.strip()
        if q_clean:
            st.session_state.search_query = q_clean
            matches = cached_search_company(q_clean)
            st.session_state.search_matches = matches
            if matches:
                st.session_state.selected_ticker = matches[0]["symbol"]
            else:
                st.session_state.selected_ticker = resolve_canonical_symbol(q_clean)
            st.rerun()

    if reset_clicked:
        st.session_state.search_query = "NVIDIA"
        st.session_state.selected_ticker = "NVDA"
        st.session_state.search_matches = cached_search_company("NVIDIA")
        st.rerun()

    # Dropdown for matching listings/exchanges
    matches = st.session_state.get("search_matches", [])
    if matches:
        options = [m["label"] for m in matches]
        symbols = [m["symbol"] for m in matches]

        curr_sym_code = st.session_state.selected_ticker
        default_idx = symbols.index(curr_sym_code) if curr_sym_code in symbols else 0

        def on_exchange_change():
            sel_label = st.session_state.listing_selector
            for m in matches:
                if m["label"] == sel_label:
                    st.session_state.selected_ticker = m["symbol"]
                    break

        st.sidebar.selectbox(
            "📋 Matching Listings / Exchanges:",
            options=options,
            index=default_idx,
            key="listing_selector",
            on_change=on_exchange_change,
            help="Choose specific exchange or listing."
        )

    # Active Stock Indicator Badge with Live Market Timing
    active_ticker = st.session_state.selected_ticker
    active_m_timing = get_market_timing(active_ticker)
    st.sidebar.markdown(f"""
    <div style="background-color: #f8fafc; border-left: 4px solid #3B82F6; border-radius: 8px; padding: 10px 14px; margin: 8px 0; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="font-size: 0.72rem; color: #64748b; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;">Active Stock</span>
            <span style="background-color: {active_m_timing['bg']}; color: {active_m_timing['color']}; border: 1px solid {active_m_timing['color']}44; font-size: 0.70rem; font-weight: 700; padding: 1px 7px; border-radius: 9999px;">
                {active_m_timing['status']}
            </span>
        </div>
        <div style="font-size: 1.25rem; font-weight: 800; color: #0f172a; margin-top: 2px;">{active_ticker}</div>
        <div style="font-size: 0.74rem; color: #64748b; margin-top: 2px;">
            {active_m_timing['country_flag']} {active_m_timing['market_name']} &bull; <b>{active_m_timing['local_time']}</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Market Timing Quick-Picks categorized by US, India, Japan
    us_timing = get_market_timing("US")
    in_timing = get_market_timing("IN")
    jp_timing = get_market_timing("JP")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚡ Popular Quick-Picks & Market Timing")
    st.sidebar.caption("Real-time trading hours and open/closed status for global exchanges:")

    # 🇺🇸 US Market
    st.sidebar.markdown(f"""
    <div style="margin-top: 6px; margin-bottom: 6px; padding: 6px 10px; background-color: #f8fafc; border-radius: 6px; border: 1px solid #e2e8f0;">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="font-weight: 700; font-size: 0.88rem; color: #0f172a;">🇺🇸 US Market ($ USD)</span>
            <span style="background-color: {us_timing['bg']}; color: {us_timing['color']}; border: 1px solid {us_timing['color']}44; font-size: 0.68rem; font-weight: 700; padding: 1px 6px; border-radius: 9999px;">
                {us_timing['status']}
            </span>
        </div>
        <div style="font-size: 0.72rem; color: #64748b; margin-top: 2px;">
            🕒 Hours: <b>{us_timing['trading_hours']}</b><br/>
            📍 New York: <b>{us_timing['local_time']}</b>
        </div>
    </div>
    """, unsafe_allow_html=True)
    us_cols = st.sidebar.columns(3)
    for i, (name, sym) in enumerate([("NVIDIA", "NVDA"), ("Apple", "AAPL"), ("Tesla", "TSLA")]):
        if us_cols[i].button(name, key=f"quick_{sym}", use_container_width=True):
            st.session_state.search_query = name
            st.session_state.selected_ticker = sym
            st.session_state.search_matches = cached_search_company(name)
            st.rerun()

    # 🇮🇳 India Market
    st.sidebar.markdown(f"""
    <div style="margin-top: 10px; margin-bottom: 6px; padding: 6px 10px; background-color: #f8fafc; border-radius: 6px; border: 1px solid #e2e8f0;">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="font-weight: 700; font-size: 0.88rem; color: #0f172a;">🇮🇳 India Market (₹ INR)</span>
            <span style="background-color: {in_timing['bg']}; color: {in_timing['color']}; border: 1px solid {in_timing['color']}44; font-size: 0.68rem; font-weight: 700; padding: 1px 6px; border-radius: 9999px;">
                {in_timing['status']}
            </span>
        </div>
        <div style="font-size: 0.72rem; color: #64748b; margin-top: 2px;">
            🕒 Hours: <b>{in_timing['trading_hours']}</b><br/>
            📍 Mumbai: <b>{in_timing['local_time']}</b>
        </div>
    </div>
    """, unsafe_allow_html=True)
    in_cols = st.sidebar.columns(3)
    for i, (name, sym) in enumerate([("Reliance", "RELIANCE.NS"), ("Tata Motors", "TMCV.NS"), ("TCS", "TCS.NS")]):
        if in_cols[i].button(name, key=f"quick_{sym}", use_container_width=True):
            st.session_state.search_query = name
            st.session_state.selected_ticker = sym
            st.session_state.search_matches = cached_search_company(name)
            st.rerun()

    # 🇯🇵 Japan Market
    st.sidebar.markdown(f"""
    <div style="margin-top: 10px; margin-bottom: 6px; padding: 6px 10px; background-color: #f8fafc; border-radius: 6px; border: 1px solid #e2e8f0;">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="font-weight: 700; font-size: 0.88rem; color: #0f172a;">🇯🇵 Japan Market (¥ JPY)</span>
            <span style="background-color: {jp_timing['bg']}; color: {jp_timing['color']}; border: 1px solid {jp_timing['color']}44; font-size: 0.68rem; font-weight: 700; padding: 1px 6px; border-radius: 9999px;">
                {jp_timing['status']}
            </span>
        </div>
        <div style="font-size: 0.72rem; color: #64748b; margin-top: 2px;">
            🕒 Hours: <b>{jp_timing['trading_hours']}</b><br/>
            📍 Tokyo: <b>{jp_timing['local_time']}</b>
        </div>
    </div>
    """, unsafe_allow_html=True)
    jp_cols = st.sidebar.columns(2)
    for i, (name, sym) in enumerate([("Toyota (7203)", "7203.T"), ("Sony (6758)", "6758.T")]):
        if jp_cols[i].button(name, key=f"quick_{sym}", use_container_width=True):
            st.session_state.search_query = name
            st.session_state.selected_ticker = sym
            st.session_state.search_matches = cached_search_company(name)
            st.rerun()

    ticker_input = active_ticker

    period = st.sidebar.selectbox(
        "Historical Period:",
        options=["3mo", "6mo", "1y", "2y", "5y"],
        index=2,
        help="Price history timeframe for technical analysis & charts."
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("⚖️ Factor Weightings")
    st.sidebar.caption("Customize the influence of each analysis pillar on the final recommendation:")

    fund_weight = st.sidebar.slider("Fundamental Weight:", min_value=10, max_value=70, value=45, step=5)
    tech_weight = st.sidebar.slider("Technical Weight:", min_value=10, max_value=70, value=35, step=5)
    sent_weight = st.sidebar.slider("News Sentiment Weight:", min_value=5, max_value=50, value=20, step=5)

    st.sidebar.markdown("---")
    st.sidebar.subheader("⏱️ Live Data Auto-Refresh")
    refresh_choice = st.sidebar.selectbox(
        "Live Market Update Frequency:",
        options=[
            "Every 5 Seconds (Ultra-Fast Live)",
            "Every 30 Seconds",
            "Every 1 Minute (60s)",
            "Every 5 Minutes",
            "Manual Refresh Only (Off)"
        ],
        index=0,
        help="Controls how often real-time prices, valuation, moving averages, and technical indicators update automatically."
    )

    refresh_interval_map = {
        "Every 5 Seconds (Ultra-Fast Live)": 5,
        "Every 30 Seconds": 30,
        "Every 1 Minute (60s)": 60,
        "Every 5 Minutes": 300,
        "Manual Refresh Only (Off)": None,
    }
    refresh_seconds = refresh_interval_map[refresh_choice]

    c_rf1, c_rf2 = st.sidebar.columns([1, 1])
    with c_rf1:
        reanalyze_clicked = st.button("🚀 Re-Analyze", use_container_width=True, type="primary")
    with c_rf2:
        manual_refresh = st.button("🔄 Refresh Now", use_container_width=True)

    if manual_refresh or reanalyze_clicked:
        st.cache_data.clear()
        st.rerun()

    if not ticker_input:
        st.warning("Please enter a valid stock ticker or company name.")
        return

    # Auto-resolve canonical symbol (supports company names, spaces, informal tickers)
    ticker_input = resolve_canonical_symbol(ticker_input)

    # Load data
    with st.spinner(f"Analyzing prices, fundamentals, dividends & news for {ticker_input}..."):
        try:
            info, price_df, financials, news, dividends = load_all_stock_data(ticker_input, period)
        except Exception as e:
            st.error(f"Failed to fetch data for ticker '{ticker_input}': {e}")
            return

    if price_df.empty or not info.get("currentPrice"):
        st.error(f"No pricing data found for '{ticker_input}'. Please check the symbol and try again.")
        return

    # Currency extraction
    curr_code = str(info.get("currency") or "USD").upper().strip()
    curr_sym = info.get("currencySymbol") or get_currency_symbol(curr_code, ticker_input)

    # Compute Core Analysis Engines
    tech_analyzer = TechnicalAnalyzer(price_df, currency_symbol=curr_sym)
    tech_result = tech_analyzer.evaluate_signals()

    fund_analyzer = FundamentalAnalyzer(info, financials)
    fund_result = fund_analyzer.analyze()

    sent_analyzer = SentimentAnalyzer(news)
    sent_result = sent_analyzer.analyze()

    rec_engine = InvestmentRecommendationEngine(
        technical_result=tech_result,
        fundamental_result=fund_result,
        sentiment_result=sent_result,
        info=info,
        dividend_data=dividends,
        tech_weight=tech_weight / 100.0,
        fund_weight=fund_weight / 100.0,
        sent_weight=sent_weight / 100.0,
    )
    rec_result = rec_engine.generate_recommendation()

    curr_price = info.get("currentPrice", 0.0)
    rec_badge = rec_result["recommendation"]
    badge_bg = rec_result["badge_color"]
    score = rec_result["composite_score"]
    target_price = rec_result["target_price"]
    upside = rec_result["upside_percent"]
    proj_price = rec_result.get("positive_projected_price", target_price)
    proj_upside = rec_result.get("positive_upside_percent", upside)
    stop_loss = rec_result["suggested_stop_loss"]

    # Pre-calculate technical indicator variables for Tab 4 and downstream widgets
    tech_details = tech_result.get("details", {})
    sma_20 = tech_details.get("sma_20", 0.0)
    sma_50 = tech_details.get("sma_50", 0.0)
    sma_200 = tech_details.get("sma_200", 0.0)
    pct_sma20 = ((curr_price - sma_20) / sma_20 * 100) if sma_20 else 0.0
    pct_sma50 = ((curr_price - sma_50) / sma_50 * 100) if sma_50 else 0.0
    pct_sma200 = ((curr_price - sma_200) / sma_200 * 100) if sma_200 else 0.0

    rsi_val = tech_details.get("rsi", 50.0)
    if rsi_val >= 70:
        rsi_badge = "🔴 Overbought (> 70)"
    elif rsi_val <= 30:
        rsi_badge = "🔵 Oversold (< 30)"
    elif rsi_val >= 50:
        rsi_badge = "🟢 Bullish (50-70)"
    else:
        rsi_badge = "🟡 Neutral (30-50)"

    macd_val = tech_details.get("macd", 0.0)
    macd_sig = tech_details.get("macd_signal", 0.0)
    macd_hist = tech_details.get("macd_hist", 0.0)
    macd_status = "🟢 Bullish Cross" if macd_hist >= 0 else "🔴 Bearish Pressure"

    # Render top live market banner, valuation, and indicator strips as an auto-refresh fragment
    live_fragment = st.fragment(run_every=refresh_seconds, key=f"live_metrics_{ticker_input}")(render_live_metrics_strip)
    live_fragment(ticker_input, period, fund_weight, tech_weight, sent_weight, refresh_choice, refresh_seconds)

    # =========================================================================
    # OPTIONAL ON-DEMAND PORTFOLIO POSITION & SMART AVERAGE-DOWN ADVISOR
    # =========================================================================
    with st.expander("💼 Analyze My Position in this Stock (Portfolio & Average-Down Advisor)", expanded=False):
        st.markdown(f"#### 💼 Portfolio Position & Smart Average-Down Strategy for {info.get('shortName', ticker_input)}")
        st.caption("Input your holdings to calculate real-time P&L, determine whether to maintain, exit, or average down, and optimize transaction costs.")

        p_c1, p_c2, p_c3 = st.columns(3)
        with p_c1:
            p_shares = st.number_input("Shares Owned", min_value=1, value=100, step=1, key=f"shares_{ticker_input}")
        with p_c2:
            p_avg_price = st.number_input(f"Your Average Buy Price ({curr_sym})", min_value=0.01, value=float(curr_price), step=1.0, key=f"avg_price_{ticker_input}")
        with p_c3:
            p_extra_cash = st.number_input(f"Available Cash for Averaging ({curr_sym}) [Optional]", min_value=0.0, value=0.0, step=1000.0, key=f"extra_cash_{ticker_input}")

        p_invested = p_shares * p_avg_price
        p_current_val = p_shares * curr_price
        p_pnl = p_current_val - p_invested
        p_pnl_pct = ((curr_price - p_avg_price) / p_avg_price) * 100
        p_be_gap = max(0.0, p_avg_price - curr_price)
        p_be_pct = (p_be_gap / curr_price * 100) if curr_price > 0 else 0

        # P&L Metrics row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Invested Capital", f"{curr_sym}{p_invested:,.2f}", f"{p_shares:,} shares")
        m2.metric("Current Market Value", f"{curr_sym}{p_current_val:,.2f}", f"CMP: {curr_sym}{curr_price:,.2f}")
        m3.metric("Unrealized P&L", f"{curr_sym}{p_pnl:+,.2f}", f"{p_pnl_pct:+.2f}%", delta_color="normal")
        m4.metric("Break-Even Gap", f"{curr_sym}{p_be_gap:,.2f}" if p_be_gap > 0 else "Profitable", f"+{p_be_pct:.1f}% required" if p_be_gap > 0 else "In Profit 🟢")

        # Multi-factor position evaluation
        p_comp_score = rec_result.get("composite_score", 0.0)
        p_rec = rec_result.get("recommendation", "HOLD")
        p_fund_safety = fund_result.get("safety_rate", 50.0)
        p_rsi = tech_details.get("rsi", 50.0)
        p_target = target_price
        p_stop = stop_loss
        p_support = tech_details.get("support", curr_price * 0.92)
        p_sma200 = tech_details.get("sma_200", curr_price)

        # Decision Rules
        p_action_type = "MAINTAIN"
        p_badge = ""
        p_color = ""
        p_title = ""
        p_detail = ""
        p_show_avg_down = False

        if p_pnl_pct >= 15 and (curr_price >= p_target * 0.95 or p_rsi >= 70 or "SELL" in p_rec):
            p_action_type = "TRIM"
            p_badge = "🟡 BOOK PARTIAL PROFITS / TRIM POSITION"
            p_color = "#F59E0B"
            p_title = f"Position is up +{p_pnl_pct:.1f}% — Lock in gains near model target / overbought territory"
            p_detail = f"Your holding has generated solid gains ({curr_sym}{p_pnl:+,.2f}). With RSI at {p_rsi:.1f} and current price nearing target ({curr_sym}{p_target:,.2f}), recommended action is to **trim 30% to 50%** of your position to lock in profit, while holding remaining shares with a raised trailing stop-loss at {curr_sym}{p_stop:,.2f} to ride further upside risk-free."
        elif p_pnl_pct < -5 and (p_comp_score < -5 or p_fund_safety < 45 or "SELL" in p_rec or curr_price < p_stop):
            p_action_type = "EXIT"
            p_badge = "🔴 EXIT / CUT LOSS — DO NOT AVERAGE DOWN"
            p_color = "#EF4444"
            p_title = "Fundamental or technical breakdown detected — Capital preservation priority"
            p_detail = f"**Strict Capital Protection Rule:** Never average down into a stock experiencing deteriorating fundamentals ({p_fund_safety:.0f}% Safe) or negative momentum (Score: {p_comp_score:+.1f}). Averaging down on failing businesses leads to severe capital destruction. Recommended action: **Exit or trim 50%** to preserve capital and redeploy into fundamentally robust compounders."
        elif p_pnl_pct <= -6 and (p_comp_score >= 15 or "BUY" in p_rec) and p_fund_safety >= 55:
            p_action_type = "AVERAGE_DOWN"
            p_show_avg_down = True
            p_badge = "🔵 SMART AVERAGE DOWN RECOMMENDED (QUALITY DIP)"
            p_color = "#2563EB"
            p_title = f"Stock is fundamentally healthy ({p_fund_safety:.0f}% Safe) at a temporary market discount"
            p_detail = f"The company maintains high fundamental health, safe liquidity, and positive catalyst support (Rating: **{p_rec}**, Score: {p_comp_score:+.1f}). The current pullback of {p_pnl_pct:.1f}% presents an attractive accumulation opportunity. Recommended action: **Average down in disciplined tranches** at verified support to lower your cost basis without inflating transaction costs."
        else:
            p_action_type = "MAINTAIN"
            p_badge = "🟢 MAINTAIN POSITION (HOLD & LET WINNERS RUN)"
            p_color = "#10B981"
            p_title = f"Position is in profit (+{p_pnl_pct:.1f}%) — Thesis intact" if p_pnl >= 0 else f"Mild fluctuation ({p_pnl_pct:.1f}%) — No action needed"
            p_detail = f"Your investment thesis remains intact. Fundamental safety is verified ({p_fund_safety:.0f}% safe) and quantitative momentum is aligned (Rating: **{p_rec}**). There is no reason to average down or trigger premature trades. Recommended action: **Maintain current position** and keep a protective stop-loss active at {curr_sym}{p_stop:,.2f}."

        st.markdown(f"""
        <div style="background-color: {p_color}15; border-left: 5px solid {p_color}; padding: 14px 18px; border-radius: 8px; margin: 12px 0;">
            <div style="color: {p_color}; font-weight: 700; font-size: 0.85rem; margin-bottom: 4px;">{p_badge}</div>
            <div style="color: #0f172a; font-weight: 700; font-size: 1.05rem; margin-bottom: 6px;">{p_title}</div>
            <div style="color: #334155; font-size: 0.95rem; line-height: 1.5;">{p_detail}</div>
        </div>
        """, unsafe_allow_html=True)

        # --- Average-Down to Current Market Rate (CMP) Strategy ---
        if p_avg_price > curr_price and curr_price > 0:
            st.markdown(f"##### 🎯 Average-Down to Current Market Rate (CMP {curr_sym}{curr_price:,.2f}) Strategy")
            st.caption(f"Currently holding **{p_shares:,} shares @ {curr_sym}{p_avg_price:,.2f}**. Gap to market rate: **{curr_sym}{p_be_gap:,.2f}** (+{p_be_pct:.1f}% recovery needed).")

            # 4 Pre-computed Tiers
            def calc_tier(add_shares):
                cost = add_shares * curr_price
                tot = p_shares + add_shares
                new_avg = (p_invested + cost) / tot
                red_pct = ((p_avg_price - new_avg) / p_avg_price) * 100
                gap_pct = ((new_avg - curr_price) / curr_price) * 100
                return add_shares, cost, tot, new_avg, red_pct, gap_pct

            t1_qty, t1_cost, t1_tot, t1_avg, t1_red, t1_gap = calc_tier(max(1, int(round(p_shares))))
            t2_qty, t2_cost, t2_tot, t2_avg, t2_red, t2_gap = calc_tier(max(1, int(round(p_shares * 3))))
            
            t3_target = min(p_avg_price * 0.98, curr_price * 1.05)
            t3_needed = max(1, int(math.ceil(p_shares * (p_avg_price - t3_target) / max(0.01, t3_target - curr_price))))
            t3_qty, t3_cost, t3_tot, t3_avg, t3_red, t3_gap = calc_tier(t3_needed)

            t4_target = min(p_avg_price * 0.99, curr_price * 1.02)
            t4_needed = max(1, int(math.ceil(p_shares * (p_avg_price - t4_target) / max(0.01, t4_target - curr_price))))
            t4_qty, t4_cost, t4_tot, t4_avg, t4_red, t4_gap = calc_tier(t4_needed)

            tc1, tc2, tc3, tc4 = st.columns(4)
            with tc1:
                st.metric("Tier 1: 50% Gap Closer (1x)", f"+{t1_qty:,} shares", f"Cost: {curr_sym}{t1_cost:,.2f}")
                st.caption(f"New Avg: **{curr_sym}{t1_avg:,.2f}** (-{t1_red:.1f}%)")
            with tc2:
                st.metric("Tier 2: 75% Gap Closer (3x)", f"+{t2_qty:,} shares", f"Cost: {curr_sym}{t2_cost:,.2f}")
                st.caption(f"New Avg: **{curr_sym}{t2_avg:,.2f}** (-{t2_red:.1f}%)")
            with tc3:
                st.metric("Tier 3: Within 5% of CMP", f"+{t3_qty:,} shares", f"Cost: {curr_sym}{t3_cost:,.2f}")
                st.caption(f"New Avg: **{curr_sym}{t3_avg:,.2f}** (+{t3_gap:.1f}% to green)")
            with tc4:
                st.metric("Tier 4: Near CMP (≤2%)", f"+{t4_qty:,} shares", f"Cost: {curr_sym}{t4_cost:,.2f}")
                st.caption(f"New Avg: **{curr_sym}{t4_avg:,.2f}** (Practically at CMP!)")

            # Interactive Custom Target Average Simulator
            st.markdown("###### 🎛️ Interactive Target Average Simulator")
            sim_col1, sim_col2 = st.columns(2)
            with sim_col1:
                desired_avg = st.number_input(
                    f"Desired Target Average Price ({curr_sym})",
                    min_value=float(round(curr_price * 1.005, 2)),
                    max_value=float(round(p_avg_price * 0.995, 2)),
                    value=float(round(t4_avg, 2)),
                    step=0.25,
                    key=f"sim_target_{ticker_input}"
                )
            with sim_col2:
                sim_add_shares = max(1, int(math.ceil(p_shares * (p_avg_price - desired_avg) / max(0.01, desired_avg - curr_price))))
                sim_cost = sim_add_shares * curr_price
                sim_tot = p_shares + sim_add_shares
                sim_real_avg = (p_invested + sim_cost) / sim_tot
                sim_red_pct = ((p_avg_price - sim_real_avg) / p_avg_price) * 100
                sim_gap_pct = ((sim_real_avg - curr_price) / curr_price) * 100

                st.write("")
                st.write(f"👉 **Action Plan:** Buy **+{sim_add_shares:,} shares** @ CMP ({curr_sym}{curr_price:,.2f})")
                st.write(f"💰 **Capital Required:** **{curr_sym}{sim_cost:,.2f}**")

            res_c1, res_c2, res_c3 = st.columns(3)
            res_c1.metric("Resulting Average Price", f"{curr_sym}{sim_real_avg:,.2f}", f"-{curr_sym}{(p_avg_price - sim_real_avg):,.2f} (-{sim_red_pct:.1f}%)", delta_color="inverse")
            res_c2.metric("New Total Holdings", f"{sim_tot:,} shares", f"Total Inv: {curr_sym}{(p_invested + sim_cost):,.2f}")
            res_c3.metric("New Recovery Gap", f"+{sim_gap_pct:.1f}%", "Distance to break-even")

            # Extra cash budget analysis if provided
            if p_extra_cash > 0:
                cash_qty = int(p_extra_cash // curr_price)
                if cash_qty > 0:
                    c_qty, c_cost, c_tot, c_avg, c_red, c_gap = calc_tier(cash_qty)
                    st.success(f"💵 **Budget Analysis for your {curr_sym}{p_extra_cash:,.2f} cash:** You can buy **+{cash_qty:,} shares** @ CMP. This lowers your average from {curr_sym}{p_avg_price:,.2f} down to **{curr_sym}{c_avg:,.2f}** (-{c_red:.1f}% cost reduction), leaving only **+{c_gap:.1f}%** recovery needed to turn green!")
                else:
                    st.warning(f"💵 Available cash of {curr_sym}{p_extra_cash:,.2f} is less than 1 share at CMP ({curr_sym}{curr_price:,.2f}).")
        elif curr_price >= p_avg_price:
            st.success(f"🟢 **Position is Already Profitable!** Your average buy price ({curr_sym}{p_avg_price:,.2f}) is lower than the current market rate ({curr_sym}{curr_price:,.2f}). Averaging down is not applicable. Adding more shares at CMP is pyramiding into winners.")

        st.info("💡 **Transaction Cost Minimization Rule**: Accumulate in **2 disciplined batches (50% at Initial Support, 50% at Major Support)** rather than frequent micro-buys to save on DP charges, turnover taxes, and brokerage. Do not average down unless the stock dips by at least **7%–10%** below your average purchase price.")


    # --- 5 Main Navigation Tabs ---
    tab_thesis, tab_div, tab_fund, tab_tech, tab_news = st.tabs([
        "🎯 Investment Thesis & Why Buy/Sell",
        "💰 Dividend History & Payouts",
        "📊 Fundamental Health (Safe Benchmarks)",
        "📈 Price & Technical Indicators",
        "📰 News & Market Sentiment"
    ])

    # ==========================================
    # TAB 1: INVESTMENT THESIS & WHY BUY / SELL
    # ==========================================
    with tab_thesis:
        if rec_badge in ["BUY", "STRONG BUY"]:
            st.subheader(f"💡 Why Buy {info.get('shortName', ticker_input)}? (Core Investment Rationale)")
        elif rec_badge == "HOLD":
            st.subheader(f"💡 Why Hold {info.get('shortName', ticker_input)}? (Wait & Watch Thesis)")
        else:
            st.subheader(f"⚠️ Why Sell / Trim {info.get('shortName', ticker_input)}? (Key Headwinds & Risk)")

        # Render structured core reasons
        core_reasons = rec_result.get("core_reasons", [])
        if core_reasons:
            for r in core_reasons:
                badge_text = r.get("badge", "")
                badge_color = (
                    "#10B981"
                    if any(k in badge_text for k in ("Safe", "Upward", "Cash", "Quality", "Target", "Good", "Confirmation"))
                    else ("#F59E0B" if any(k in badge_text for k in ("Neutral", "Guardrail", "Mixed")) else "#EF4444")
                )
                st.markdown(f"""
                <div style="background-color: #f8fafc; border-left: 5px solid {badge_color}; padding: 14px 18px; border-radius: 8px; margin-bottom: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.04);">
                    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 6px;">
                        <span style="background-color: {badge_color}22; color: {badge_color}; padding: 3px 10px; border-radius: 6px; font-weight: 700; font-size: 0.8rem;">
                            {badge_text}
                        </span>
                        <strong style="color: #0f172a; font-size: 1.05rem;">{r.get('title', '')}</strong>
                    </div>
                    <div style="color: #334155; font-size: 0.95rem; line-height: 1.5;">
                        {r.get('detail', '')}
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Analysis synthesized based on current quantitative multi-factor parameters.")

        st.markdown("---")

        # 3 Pillar Summary Cards
        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            st.metric(
                label=f"Fundamental Health ({fund_weight}%)",
                value=f"{fund_result.get('safety_rate', 0):.0f}% Safe",
                delta=f"{fund_result.get('safe_count', 0)} of {fund_result.get('total_metrics', 0)} Safe Limits"
            )
            st.progress(int(fund_result.get("safety_rate", 50)))

        with col_s2:
            st.metric(
                label=f"Technical Momentum ({tech_weight}%)",
                value=f"{tech_result.get('score', 0):+.1f} / 100",
                delta=tech_result.get("label")
            )
            st.progress(max(0, min(100, int((tech_result.get("score", 0) + 100) / 2))))

        with col_s3:
            st.metric(
                label=f"News & Sentiment ({sent_weight}%)",
                value=f"{sent_result.get('score', 0):+.1f} / 100",
                delta=sent_result.get("label")
            )
            st.progress(max(0, min(100, int((sent_result.get("score", 0) + 100) / 2))))

        st.markdown("---")

        # Target Scenarios & Action Plan
        c_desc, c_scen = st.columns([3, 2])
        with c_desc:
            st.markdown("### 🏢 Business Overview")
            st.write(info.get("businessSummary", "No company summary available."))

        with c_scen:
            st.markdown("### 📌 Target Price Scenarios")
            high_target = proj_price if proj_price > 0 else (info.get("targetHighPrice") or (target_price * 1.15))

            scen_df = pd.DataFrame({
                "Scenario": ["Positive-Condition 12M Projection", "Base Model Target", "Bear Case / Stop-Loss"],
                "Price": [f"{curr_sym}{high_target:,.2f}", f"{curr_sym}{target_price:,.2f}", f"{curr_sym}{stop_loss:,.2f}"],
                "Implied Return": [
                    f"{((high_target - curr_price) / curr_price * 100):+.1f}%",
                    f"{upside:+.1f}%",
                    f"{((stop_loss - curr_price) / curr_price * 100):+.1f}%"
                ]
            })
            st.table(scen_df)

        pos_drivers = rec_result.get("positive_projection_drivers", [])
        st.markdown(f"### 📈 Positive-Condition Future Price Drivers ({curr_sym}{proj_price:,.2f} / {proj_upside:+.1f}%)")
        if pos_drivers:
            drv_cols = st.columns(min(3, len(pos_drivers)))
            for idx, d in enumerate(pos_drivers):
                with drv_cols[idx % len(drv_cols)]:
                    st.success(f"**{d.get('condition')} (+{d.get('impact_pct', 0):.1f}%)**\n\n{d.get('detail')}")
        else:
            st.info("Limited positive growth/news/trend conditions identified right now; projection stays near baseline.")

        st.markdown("---")
        report_gen = ReportGenerator(info, rec_result, tech_result, fund_result, sent_result, dividends)
        full_report_md = report_gen.generate_markdown()

        st.download_button(
            label="📥 Download Complete Equity Research Report (.md)",
            data=full_report_md,
            file_name=f"{ticker_input}_Investment_Report_{datetime.datetime.now().strftime('%Y%m%d')}.md",
            mime="text/markdown",
            use_container_width=True
        )

    # ==========================================
    # TAB 2: DIVIDEND HISTORY & PAYOUTS
    # ==========================================
    with tab_div:
        st.subheader("💰 Dividend Profile & Historical Payout Analysis")

        if dividends.get("has_dividends"):
            div_rate = float(dividends.get("dividend_rate", 0.0) or 0.0)
            div_yield = float(dividends.get("dividend_yield", 0.0) or 0.0)
            live_p = float(info.get("currentPrice") or 0.0)
            if div_rate > 0 and live_p > 0:
                div_yield = round((div_rate / live_p) * 100.0, 2)
            payout = float(dividends.get("payout_ratio", 0.0) or 0.0)
            ex_date = dividends.get("ex_dividend_date", "N/A")
            freq = dividends.get("frequency", "Quarterly")

            payout_status = "🟢 Safe (< 60%)" if payout <= 60 else ("🟡 Moderate (60-85%)" if payout <= 85 else "🔴 High Risk (> 85%)")

            # Metric Cards
            d_cols = st.columns(4)
            with d_cols[0]:
                st.metric("Annual Dividend Rate", f"{curr_sym}{div_rate:.2f} / share")
            with d_cols[1]:
                st.metric("Dividend Yield", f"{div_yield:.2f}%")
            with d_cols[2]:
                st.metric("Payout Ratio", f"{payout:.1f}%", delta=payout_status)
            with d_cols[3]:
                st.metric("Ex-Dividend Date", ex_date, delta=f"{freq} Payouts")

            st.info(f"**Dividend Summary**: {dividends.get('summary', '')}")

            st.markdown("---")

            # Yearly History Chart and Table
            yearly_df = dividends.get("yearly_history", pd.DataFrame())
            if not yearly_df.empty:
                st.markdown("### 📅 Total Dividend Given Per Share Per Year (As on Date)")
                c_ch, c_tb = st.columns([3, 2])

                with c_ch:
                    # Bar chart of total dividend per year
                    fig_div = go.Figure()
                    # Filter recent 10 years
                    recent_yearly = yearly_df.head(10).sort_values("Year", ascending=True)
                    fig_div.add_trace(go.Bar(
                        x=recent_yearly["Year"].astype(str),
                        y=recent_yearly["total_dividend"],
                        marker_color="#10B981",
                        text=[f"{curr_sym}{v:.2f}" for v in recent_yearly["total_dividend"]],
                        textposition="auto"
                    ))
                    fig_div.update_layout(
                        title=f"Annual Dividend Paid Per Share ({curr_sym})",
                        xaxis_title="Year",
                        yaxis_title=f"Total Dividend Amount ({curr_sym})",
                        template="plotly_white",
                        height=360,
                        margin=dict(l=40, r=40, t=40, b=40)
                    )
                    st.plotly_chart(fig_div, use_container_width=True)

                with c_tb:
                    st.markdown("**Yearly Payout Summary Table**")
                    disp_yearly = yearly_df.copy()
                    disp_yearly.columns = ["Year", f"Total Dividend Paid ({curr_sym})", "Payouts in Year"]
                    st.dataframe(disp_yearly, use_container_width=True, hide_index=True)

            st.markdown("---")

            # Recent Quarterly & Interim Payouts
            recent_payouts = dividends.get("recent_payouts", pd.DataFrame())
            if not recent_payouts.empty:
                st.markdown("### 📋 Recent Quarterly & Interim Dividend Distributions")
                st.caption("Detailed record of each dividend payment made to shareholders:")
                disp_recent = recent_payouts.copy()
                disp_recent.columns = ["Payment Date", f"Amount Paid ({curr_sym} / share)"]
                st.dataframe(disp_recent, use_container_width=True, hide_index=True)

        else:
            st.markdown("""
            <div style="background-color: #f1f5f9; border-left: 6px solid #64748b; padding: 20px; border-radius: 10px; margin-top: 10px;">
                <h4 style="margin: 0 0 8px 0; color: #1e293b;">🚫 Non-Dividend Paying Stock</h4>
                <p style="margin: 0; color: #475569; font-size: 1rem;">
                    This company does not currently distribute cash dividends. All generated cash flows and earnings are reinvested directly into research, operational expansion, and capital growth.
                </p>
            </div>
            """, unsafe_allow_html=True)

    # ==========================================
    # TAB 3: FUNDAMENTAL HEALTH & BENCHMARKS
    # ==========================================
    with tab_fund:
        st.subheader("📊 Fundamental Valuation & Safety Benchmark Analysis")
        st.caption("Each metric is quantitatively tested against conservative institutional safe limits:")

        # Health Rate Banner
        safety_rate = fund_result.get("safety_rate", 0)
        s_cnt = fund_result.get("safe_count", 0)
        m_cnt = fund_result.get("moderate_count", 0)
        r_cnt = fund_result.get("risk_count", 0)

        f_cols = st.columns(4)
        with f_cols[0]:
            st.metric("Fundamental Safety Rate", f"{safety_rate:.0f}%", delta=fund_result.get("label"))
        with f_cols[1]:
            st.metric("🟢 Within Safe Limit", f"{s_cnt} metrics")
        with f_cols[2]:
            st.metric("🟡 Moderate Range", f"{m_cnt} metrics")
        with f_cols[3]:
            st.metric("🔴 Outside Safe Limit (Risk)", f"{r_cnt} metrics")

        st.markdown("---")

        # Categorized Benchmark Tables with Green/Red Badges
        for cat in fund_result.get("detailed_benchmarks", []):
            st.markdown(f"#### 🏷️ {cat['category']}")
            cat_rows = []
            for item in cat.get("items", []):
                cat_rows.append({
                    "Metric": item["name"],
                    "Current Value": item["value"],
                    "Institutional Safe Limit": item["benchmark"],
                    "Status Indicator": item["indicator"],
                    "Verdict & Analysis": item["verdict"]
                })
            df_cat = pd.DataFrame(cat_rows)
            st.dataframe(df_cat, use_container_width=True, hide_index=True)

        st.markdown("---")

        # Visual Financial Charts
        income_stmt = financials.get("income_statement", pd.DataFrame())
        if not income_stmt.empty:
            st.subheader("📊 Annual Revenue vs. Net Income Growth")

            possible_rev_keys = ["Total Revenue", "Operating Revenue", "Revenue"]
            possible_ni_keys = ["Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"]

            rev_row = None
            for k in possible_rev_keys:
                if k in income_stmt.index:
                    rev_row = income_stmt.loc[k]
                    break

            ni_row = None
            for k in possible_ni_keys:
                if k in income_stmt.index:
                    ni_row = income_stmt.loc[k]
                    break

            if rev_row is not None and ni_row is not None:
                years = [str(col)[:10] for col in rev_row.index[::-1]]
                rev_vals = [float(val) / 1e9 if pd.notnull(val) else 0.0 for val in rev_row.values[::-1]]
                ni_vals = [float(val) / 1e9 if pd.notnull(val) else 0.0 for val in ni_row.values[::-1]]

                fin_fig = go.Figure()
                fin_fig.add_trace(go.Bar(x=years, y=rev_vals, name=f"Revenue ({curr_sym}B)", marker_color="#3B82F6"))
                fin_fig.add_trace(go.Bar(x=years, y=ni_vals, name=f"Net Income ({curr_sym}B)", marker_color="#10B981"))
                fin_fig.update_layout(
                    barmode="group",
                    title=f"Revenue vs Net Income ({curr_sym} Billions)",
                    template="plotly_white",
                    height=360,
                    margin=dict(l=40, r=40, t=40, b=40)
                )
                st.plotly_chart(fin_fig, use_container_width=True)

        # Raw Statements Viewer
        st.markdown("### 📑 Official Financial Statements")
        stmt_choice = st.radio(
            "Select Statement to View:",
            ["Income Statement", "Balance Sheet", "Cash Flow"],
            horizontal=True
        )

        stmt_map = {
            "Income Statement": financials.get("income_statement"),
            "Balance Sheet": financials.get("balance_sheet"),
            "Cash Flow": financials.get("cash_flow"),
        }

        chosen_df = stmt_map.get(stmt_choice)
        if chosen_df is not None and not chosen_df.empty:
            formatted_df = chosen_df.copy()
            st.dataframe(formatted_df, use_container_width=True)
        else:
            st.info(f"Detailed raw {stmt_choice} not provided by data source for this ticker.")

    # ==========================================
    # TAB 4: PRICE & TECHNICAL INDICATORS
    # ==========================================
    with tab_tech:
        st.subheader("📈 Interactive Price Chart & Technical Analysis")

        c_c1, c_c2 = st.columns(2)
        with c_c1:
            show_sma = st.checkbox("Overlay Moving Averages (SMA 20, 50, 200)", value=True)
        with c_c2:
            show_bb = st.checkbox("Overlay Bollinger Bands (20, 2σ)", value=True)

        tech_details = tech_result.get("details", {})
        support_val = tech_details.get("support", 0.0)
        resistance_val = tech_details.get("resistance", 0.0)

        chart_fig = build_candlestick_chart(
            tech_analyzer.df, ticker_input, show_sma, show_bb, support_val, resistance_val, curr_sym=curr_sym
        )
        st.plotly_chart(chart_fig, use_container_width=True)

        # Technical Indicators Grid
        st.markdown("### 🔍 Technical Indicator & Momentum Gauges")
        g_c1, g_c2 = st.columns([1, 2])
        with g_c1:
            rsi_gauge_fig = build_rsi_gauge(tech_details.get("rsi", 50.0))
            st.plotly_chart(rsi_gauge_fig, use_container_width=True)
        with g_c2:
            st.markdown("**Moving Average Status & Cross Signals**")
            ma_df = pd.DataFrame([
                {
                    "Moving Average": "20-Day SMA (Short Term)",
                    "Level": f"{curr_sym}{sma_20:,.2f}",
                    "vs Price": f"{pct_sma20:+.1f}%",
                    "Regime": "🟢 Price Above" if curr_price >= sma_20 else "🔴 Price Below",
                    "Signal": "Bullish Momentum" if curr_price >= sma_20 else "Short-term Pullback"
                },
                {
                    "Moving Average": "50-Day SMA (Medium Term)",
                    "Level": f"{curr_sym}{sma_50:,.2f}",
                    "vs Price": f"{pct_sma50:+.1f}%",
                    "Regime": "🟢 Price Above" if curr_price >= sma_50 else "🔴 Price Below",
                    "Signal": "Medium Uptrend" if curr_price >= sma_50 else "Downside Pressure"
                },
                {
                    "Moving Average": "200-Day SMA (Macro Trend)",
                    "Level": f"{curr_sym}{sma_200:,.2f}",
                    "vs Price": f"{pct_sma200:+.1f}%",
                    "Regime": "🟢 Price Above" if curr_price >= sma_200 else "🔴 Price Below",
                    "Signal": "Bull Market Regime" if curr_price >= sma_200 else "Bear Market Regime"
                },
                {
                    "Moving Average": "Golden Cross / Death Cross",
                    "Level": f"50 SMA vs 200 SMA",
                    "vs Price": f"{((sma_50 - sma_200) / sma_200 * 100):+.1f}%" if sma_200 else "N/A",
                    "Regime": "🟢 Golden Cross Active" if tech_details.get("golden_cross") else "🔴 Death Cross State",
                    "Signal": "Macro Bullish" if tech_details.get("golden_cross") else "Macro Bearish"
                }
            ])
            st.dataframe(ma_df, use_container_width=True, hide_index=True)

        sig_cols = st.columns(4)
        with sig_cols[0]:
            st.metric("14-Day RSI", f"{tech_details.get('rsi', 50):.1f}", delta=rsi_badge)
        with sig_cols[1]:
            st.metric("MACD Line", f"{macd_val:+.2f}", delta=f"Signal: {macd_sig:+.2f}")
        with sig_cols[2]:
            st.metric("50-Day SMA", f"{curr_sym}{tech_details.get('sma_50', 0):,.2f}", delta=f"{pct_sma50:+.1f}% vs Price")
        with sig_cols[3]:
            st.metric("14-Day ATR (Volatility)", f"{curr_sym}{tech_details.get('atr', 0):,.2f}")

        # Signal details table
        signals_data = []
        for s in tech_result.get("signals", []):
            signals_data.append({
                "Indicator": s["name"],
                "Signal": s["signal"],
                "Analysis": s["desc"]
            })
        st.dataframe(pd.DataFrame(signals_data), use_container_width=True, hide_index=True)

    # ==========================================
    # TAB 5: NEWS & SENTIMENT BREAKDOWN
    # ==========================================
    with tab_news:
        st.subheader("📰 Recent News & Media Sentiment Analysis")

        col_ns1, col_ns2 = st.columns([1, 2])
        with col_ns1:
            st.metric("Sentiment Polarity Score", f"{sent_result.get('score', 0):+.1f} / 100", delta=sent_result.get("label"))

            donut_fig = go.Figure(data=[go.Pie(
                labels=["Bullish", "Neutral", "Bearish"],
                values=[sent_result.get("bullish_pct", 0), sent_result.get("neutral_pct", 100), sent_result.get("bearish_pct", 0)],
                hole=0.6,
                marker_colors=["#10B981", "#E2E8F0", "#EF4444"]
            )])
            donut_fig.update_layout(
                showlegend=True,
                height=240,
                margin=dict(l=10, r=10, t=10, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=-0.2)
            )
            st.plotly_chart(donut_fig, use_container_width=True)

        with col_ns2:
            st.markdown("#### 📣 Sentiment Summary")
            st.write(sent_result.get("summary", "No news summary."))

            st.info(
                "**Sentiment Methodology**: Headlines are analyzed using a specialized financial NLP lexicon "
                "detecting catalysts (earnings beats, dividend hikes, upgrades, breakthroughs) versus "
                "risks (downgrades, misses, lawsuits, layoffs, macro headwinds)."
            )

        st.markdown("---")
        good_news = sent_result.get("good_news", [])
        bad_news = sent_result.get("bad_news", [])
        st.markdown(f"### ⚖️ Recent Good vs Bad News Impact — **{sent_result.get('news_verdict', 'Neutral')}**")
        g_col, b_col = st.columns(2)
        with g_col:
            st.markdown(f"#### 🟢 Recent Good News ({len(good_news)})")
            if good_news:
                for gn in good_news[:4]:
                    st.success(f"**[{gn['title']}]({gn['link']})**\n\n{gn['publisher']} • {gn['date']} (Score: {gn['sentiment_score']:+.2f})")
            else:
                st.caption("No distinctly bullish headlines in recent coverage.")
        with b_col:
            st.markdown(f"#### 🔴 Recent Bad News ({len(bad_news)})")
            if bad_news:
                for bn in bad_news[:4]:
                    st.error(f"**[{bn['title']}]({bn['link']})**\n\n{bn['publisher']} • {bn['date']} (Score: {bn['sentiment_score']:+.2f})")
            else:
                st.caption("No distinctly bearish headlines in recent coverage.")

        st.markdown("---")
        st.subheader("🗞️ Latest Articles & Polarity Classification")

        articles = sent_result.get("analyzed_articles", [])
        if articles:
            for art in articles:
                sent_label = art["sentiment_label"]
                if sent_label == "Bullish":
                    tag_color = "#10B981"
                    tag_emoji = "🟢"
                elif sent_label == "Bearish":
                    tag_color = "#EF4444"
                    tag_emoji = "🔴"
                else:
                    tag_color = "#64748B"
                    tag_emoji = "⚪"

                st.markdown(f"""
                <div style="border-left: 4px solid {tag_color}; padding: 12px 16px; background-color: #f8fafc; border-radius: 6px; margin-bottom: 12px;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span style="font-weight: 700; color: {tag_color}; font-size: 0.85rem;">
                            {tag_emoji} {sent_label.upper()} (Score: {art['sentiment_score']:+.2f})
                        </span>
                        <span style="color: #94a3b8; font-size: 0.8rem;">{art['publisher']} • {art['date']}</span>
                    </div>
                    <div style="font-size: 1.05rem; font-weight: 600; margin-top: 6px;">
                        <a href="{art['link']}" target="_blank" style="text-decoration: none; color: #1e293b;">
                            {art['title']}
                        </a>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No recent news articles found for this ticker.")


if __name__ == "__main__":
    main()
