# 📈 Stock Market Intelligence & Investment Analyzer

A comprehensive, institutional-grade equity analysis and investment decision platform built in Python and Streamlit. The application performs deep quantitative evaluations across **Stock Prices (Technicals)**, **Financial Reports (Fundamentals with Green/Red Benchmarks)**, **Dividend History (Yearly & Interim/Quarterly)**, and **Recent Media (News Sentiment)** to generate actionable **Buy / Sell / Hold recommendations with concrete rationales**, price targets, and exportable research reports.

---

## 🌟 Key Features

1. **💰 Comprehensive Dividend Analysis**:
   - **Dividend Status**: Identifies whether a company pays dividends or reinvests for capital growth.
   - **Key Metrics**: Annual Dividend Rate ($/₹ per share), Dividend Yield (%), Payout Ratio (with Green/Red safety classification), and Ex-Dividend Date.
   - **Historical Payouts as on Date**: Interactive bar chart and table showing total dividend given per share each year and number of distributions per year.
   - **Quarterly & Interim Breakdown**: Complete chronological log of individual quarterly/interim dividend payouts with payment dates and amounts.

2. **📊 Fundamental Health with Green & Red Safe Limits**:
   - Every metric is quantitatively evaluated against institutional benchmarks:
     - 🟢 **Within Safe Limit** (Healthy / Low Risk)
     - 🟡 **Moderate Range** (Acceptable / Fair)
     - 🔴 **Outside Safe Limit** (Caution / Elevated Risk)
   - Benchmarks covered:
     - **Valuation**: Trailing P/E (`< 25.0x`), Forward P/E (`< 22.0x`), PEG Ratio (`< 1.20`), Price-to-Book (`< 3.5x`)
     - **Profitability**: Net Profit Margin (`> 12.0%`), Operating Margin (`> 15.0%`), ROE (`> 15.0%`)
     - **Solvency**: Debt-to-Equity (`< 0.80x`), Current Ratio (`> 1.30x`), Free Cash Flow (`Positive > $0`)
     - **Growth**: YoY Revenue Growth (`> 10.0%`), YoY Earnings Growth (`> 12.0%`)
   - Overview banner showing the % of metrics within safe limits.
   - Annual Revenue vs Net Income chart and raw financial statement browser.

3. **🎯 Explicit "Why Buy / Why Sell" Core Investment Rationale**:
   - Prominent, structured decision breakdown detailing the exact reasons behind the recommendation:
     - ✅ **Safe Fundamentals**: Safety score and fortress balance sheet criteria.
     - ✅ **Dividend Income**: Cash yield, recurring return, and payout sustainability.
     - ✅ **Technical Momentum**: Trend confirmation, moving averages, RSI, and MACD signals.
     - ✅ **Valuation Upside**: Expected percentage return to fair-value target.
     - ✅ **Market Sentiment**: News catalyst summary.

4. **📈 Price & Technical Indicators**:
   - Candlestick chart with volume, 20/50/200 SMAs, Bollinger Bands, and Support/Resistance lines.
   - RSI (14) momentum oscillator and MACD (12, 26, 9) signal lines & histogram.

5. **📰 News & Market Sentiment**:
   - Specialized financial NLP lexicon detecting catalysts vs risks with Bullish %, Neutral %, and Bearish % distribution.

6. **🏢 Company Name & Ticker Search**:
   - Search by company name (e.g. `Apple`, `Tesla`, `Tata Motors`, `Reliance`, `Microsoft`) or direct ticker symbol (`AAPL`, `NVDA`, `TMCV.NS`).

---

## 🚀 How to Run (Portable — Windows / macOS / Linux)

See [SETUP_GUIDE.md](./SETUP_GUIDE.md) for full step-by-step instructions.

- **Windows (one-click):** Double-click `Setup_and_Run_Windows.bat` (or `Start_HTML_App_Windows.bat` for HTML mode only)
- **macOS (one-click):** Double-click `Setup_and_Run_Mac.command` (or `Start_Stock_Analyzer.command` for HTML mode only)
- **macOS / Linux Terminal:**
  ```bash
  ./run.sh
  ```

URLs once running:
- **HTML App + Live Python API:** `http://127.0.0.1:8502/`
- **Streamlit Dashboard:** `http://localhost:8501/`
