"""
Unit tests for the Stock Market Analysis & Investment Recommendation Engine.
"""

import unittest
import pandas as pd
import numpy as np

from core.technical_analysis import TechnicalAnalyzer
from core.fundamental_analysis import FundamentalAnalyzer
from core.sentiment_analysis import SentimentAnalyzer
from core.recommendation_engine import InvestmentRecommendationEngine
from core.report_generator import ReportGenerator

class TestStockAnalyzerEngine(unittest.TestCase):

    def setUp(self):
        # Create 100 days of mock synthetic OHLCV data
        np.random.seed(42)
        dates = pd.date_range(end="2026-10-28", periods=100, freq="D")
        close_prices = 100 + np.cumsum(np.random.randn(100) * 2)
        high_prices = close_prices + np.random.rand(100) * 3
        low_prices = close_prices - np.random.rand(100) * 3
        open_prices = close_prices + np.random.randn(100)
        volume = np.random.randint(1000000, 5000000, size=100)

        self.df = pd.DataFrame({
            "Open": open_prices,
            "High": high_prices,
            "Low": low_prices,
            "Close": close_prices,
            "Volume": volume
        }, index=dates)

        # Mock company info
        self.mock_info = {
            "symbol": "AAPL",
            "shortName": "Apple Inc.",
            "longName": "Apple Inc.",
            "sector": "Technology",
            "industry": "Consumer Electronics",
            "currentPrice": 220.0,
            "previousClose": 218.0,
            "trailingPE": 22.5,
            "forwardPE": 20.0,
            "pegRatio": 1.1,
            "priceToBook": 3.2,
            "profitMargins": 0.25,
            "operatingMargins": 0.30,
            "returnOnEquity": 0.45,
            "debtToEquity": 0.45,
            "currentRatio": 1.6,
            "revenueGrowth": 0.14,
            "earningsGrowth": 0.18,
            "freeCashflow": 100000000000,
            "beta": 1.05,
            "targetMeanPrice": 255.0,
        }

        self.mock_dividends = {
            "has_dividends": True,
            "dividend_rate": 1.05,
            "dividend_yield": 0.48,
            "payout_ratio": 15.2,
            "ex_dividend_date": "2026-08-10",
            "frequency": "Quarterly",
            "summary": "Consistent quarterly dividend payer.",
            "yearly_history": pd.DataFrame({"Year": [2026, 2025, 2024], "total_dividend": [1.05, 1.00, 0.96], "payout_count": [4, 4, 4]}),
            "recent_payouts": pd.DataFrame({"Date": ["2026-08-10", "2026-05-11"], "Amount": [0.26, 0.26]})
        }

    def test_technical_analyzer(self):
        analyzer = TechnicalAnalyzer(self.df)
        self.assertIn("RSI", analyzer.df.columns)
        self.assertIn("MACD", analyzer.df.columns)
        self.assertIn("SMA_20", analyzer.df.columns)
        self.assertIn("BB_Upper", analyzer.df.columns)

        result = analyzer.evaluate_signals()
        self.assertIn("score", result)
        self.assertIn("label", result)
        self.assertTrue(-100 <= result["score"] <= 100)
        self.assertTrue(len(result["signals"]) > 0)

    def test_fundamental_analyzer_benchmarks(self):
        analyzer = FundamentalAnalyzer(self.mock_info, {})
        result = analyzer.analyze()
        self.assertIn("score", result)
        self.assertIn("label", result)
        self.assertIn("detailed_benchmarks", result)
        self.assertIn("safe_count", result)
        self.assertIn("safety_rate", result)
        self.assertTrue(result["safe_count"] > 0)
        self.assertTrue(result["safety_rate"] > 0)

    def test_sentiment_analyzer(self):
        news = [
            {"title": "Company reports record profit and beats revenue estimates sharply", "publisher": "Bloomberg"},
            {"title": "Analysts upgrade stock to Strong Buy citing massive AI expansion", "publisher": "Reuters"},
            {"title": "Minor supply chain delays reported in European factory", "publisher": "CNBC"}
        ]
        analyzer = SentimentAnalyzer(news)
        result = analyzer.analyze()
        self.assertIn("score", result)
        self.assertTrue(result["score"] > 0)
        self.assertIn(result["label"], ["Bullish", "Strongly Bullish"])
        self.assertEqual(len(result["analyzed_articles"]), 3)

    def test_recommendation_engine_reasons_to_buy(self):
        tech_result = {"score": 45.0, "label": "Bullish", "signals": [{"name": "SMA 50", "signal": "Bullish", "desc": "Price above 50 SMA"}], "details": {"support": 210.0, "atr": 4.5}}
        fund_result = {
            "score": 55.0,
            "label": "Strong Fundamentals",
            "safety_rate": 85.0,
            "safe_count": 8,
            "total_metrics": 10,
            "strengths": ["Low Debt: Debt-to-Equity is 0.45", "High Margin: Net Margin is 25%"],
            "risks": []
        }
        sent_result = {"score": 35.0, "label": "Bullish", "summary": "Optimistic headlines on earnings"}

        engine = InvestmentRecommendationEngine(
            technical_result=tech_result,
            fundamental_result=fund_result,
            sentiment_result=sent_result,
            info=self.mock_info,
            dividend_data=self.mock_dividends
        )
        rec = engine.generate_recommendation()
        self.assertIn("recommendation", rec)
        self.assertIn(rec["recommendation"], ["BUY", "STRONG BUY"])
        self.assertIn("core_reasons", rec)
        self.assertTrue(len(rec["core_reasons"]) > 0)
        self.assertTrue(rec["target_price"] > 220.0)

    def test_report_generator_with_dividends(self):
        tech_result = {"score": 40.0, "label": "Bullish", "signals": [], "details": {}}
        fund_result = {"score": 50.0, "label": "Solid Fundamentals", "safety_rate": 80, "safe_count": 8, "moderate_count": 1, "risk_count": 1, "detailed_benchmarks": []}
        sent_result = {"score": 30.0, "label": "Bullish", "analyzed_articles": []}
        rec_result = {
            "recommendation": "BUY",
            "composite_score": 42.5,
            "target_price": 255.0,
            "upside_percent": 15.9,
            "suggested_stop_loss": 208.0,
            "risk_level": "Medium",
            "factor_scores": {"Technical": 40, "Fundamental": 50, "Sentiment": 30},
            "weights": {"Technical": 35, "Fundamental": 45, "Sentiment": 20},
            "core_reasons": [{"badge": "🟢 Safe", "title": "Low Debt", "detail": "Strong solvency"}],
            "bullish_catalysts": ["Strong revenue growth"],
            "bearish_headwinds": ["High valuation multiple"]
        }

        generator = ReportGenerator(self.mock_info, rec_result, tech_result, fund_result, sent_result, self.mock_dividends)
        report_md = generator.generate_markdown()
        self.assertIn("# Equity Research & Investment Analysis Report", report_md)
        self.assertIn("Dividend Profile", report_md)
        self.assertIn("BUY", report_md)

    def test_currency_detection_and_formatting(self):
        from core.data_fetcher import get_currency_symbol, format_currency

        # Test currency symbols
        self.assertEqual(get_currency_symbol("USD"), "$")
        self.assertEqual(get_currency_symbol("INR"), "₹")
        self.assertEqual(get_currency_symbol("JPY"), "¥")
        self.assertEqual(get_currency_symbol("EUR"), "€")
        self.assertEqual(get_currency_symbol("GBP"), "£")

        # Test symbol detection from ticker suffix
        self.assertEqual(get_currency_symbol("", "RELIANCE.NS"), "₹")
        self.assertEqual(get_currency_symbol("", "TMCV.BO"), "₹")
        self.assertEqual(get_currency_symbol("", "7203.T"), "¥")
        self.assertEqual(get_currency_symbol("", "AAPL"), "$")

        # Test currency formatting
        self.assertEqual(format_currency(215.5, "USD"), "$215.50")
        self.assertEqual(format_currency(1250.75, "INR"), "₹1,250.75")
        self.assertEqual(format_currency(3050.0, "JPY"), "¥3,050")

    def test_instant_search_multimarket(self):
        from core.data_fetcher import search_company_by_name

        # US Stock
        res_us = search_company_by_name("Tesla")
        self.assertTrue(len(res_us) > 0)
        self.assertEqual(res_us[0]["symbol"], "TSLA")
        self.assertIn("$", res_us[0]["label"])

        # Indian Stock
        res_in = search_company_by_name("Reliance")
        self.assertTrue(len(res_in) > 0)
        self.assertEqual(res_in[0]["symbol"], "RELIANCE.NS")
        self.assertIn("₹", res_in[0]["label"])

        # Japanese Stock
        res_jp = search_company_by_name("Toyota")
        self.assertTrue(len(res_jp) > 0)
        self.assertEqual(res_jp[0]["symbol"], "7203.T")
        self.assertIn("¥", res_jp[0]["label"])

        # Direct Ticker Search
        res_sym = search_company_by_name("NVDA")
        self.assertTrue(len(res_sym) > 0)
        self.assertEqual(res_sym[0]["symbol"], "NVDA")

    def test_market_timing_resolution(self):
        from core.data_fetcher import get_market_timing

        us_timing = get_market_timing("NVDA")
        self.assertEqual(us_timing["market_code"], "US")
        self.assertIn("9:30 AM", us_timing["trading_hours"])
        self.assertIn("status", us_timing)

        in_timing = get_market_timing("RELIANCE.NS")
        self.assertEqual(in_timing["market_code"], "IN")
        self.assertIn("9:15 AM", in_timing["trading_hours"])
        self.assertIn("status", in_timing)

        jp_timing = get_market_timing("7203.T")
        self.assertEqual(jp_timing["market_code"], "JP")
        self.assertIn("9:00 AM", jp_timing["trading_hours"])
        self.assertIn("status", jp_timing)

if __name__ == "__main__":
    unittest.main()
