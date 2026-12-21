"""Offline tests for finance.py (no API key, no network)."""
import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import finance  # noqa: E402

POSITIONS = [
    {"symbol": "AAA", "sector": "Technology", "quantity": 10, "purchase_price": 100.0,
     "total_invested": 1000.0, "purchase_date": "2022-01-01"},
    {"symbol": "BBB", "sector": "Energy", "quantity": 20, "purchase_price": 50.0,
     "total_invested": 1000.0, "purchase_date": "2023-01-01"},
]
PRICES = {
    "AAA": {"price": 150.0, "date": "2026-12-18"},  # value 1500 -> +50%
    "BBB": {"price": 40.0, "date": "2026-12-18"},   # value 800  -> -20%
}
TODAY = date(2026, 12, 19)


def write(tmp_path, data):
    f = tmp_path / "p.json"
    f.write_text(json.dumps(data), encoding="utf-8")
    return f


# ---- validation --------------------------------------------------------
def test_load_valid(tmp_path):
    assert len(finance.load_portfolio(write(tmp_path, POSITIONS))) == 2


def test_load_missing_file(tmp_path):
    with pytest.raises(finance.PortfolioError):
        finance.load_portfolio(tmp_path / "nope.json")


def test_load_missing_field(tmp_path):
    bad = [{k: v for k, v in POSITIONS[0].items() if k != "sector"}]
    with pytest.raises(finance.PortfolioError, match="sector"):
        finance.load_portfolio(write(tmp_path, bad))


def test_load_bad_date(tmp_path):
    bad = [dict(POSITIONS[0], purchase_date="12/03/2022")]
    with pytest.raises(finance.PortfolioError, match="purchase_date"):
        finance.load_portfolio(write(tmp_path, bad))


def test_load_negative_quantity(tmp_path):
    bad = [dict(POSITIONS[0], quantity=-1)]
    with pytest.raises(finance.PortfolioError):
        finance.load_portfolio(write(tmp_path, bad))


# ---- calculations ------------------------------------------------------
def test_summary_weights_sum_to_100():
    s = finance.summarize(POSITIONS)
    assert s["total_invested"] == 2000.0
    assert sum(h["weight_pct"] for h in s["holdings"]) == pytest.approx(100, abs=0.01)
    assert s["concentration_level"] == "high"  # 50% in one sector


def test_performance_values():
    perf = finance.compute_performance(POSITIONS, PRICES, TODAY)
    assert perf["total_value"] == 2300.0
    assert perf["total_gain"] == 300.0
    assert perf["total_gain_pct"] == 15.0
    assert perf["best_performer"] == {"symbol": "AAA", "gain_pct": 50.0}
    assert perf["worst_performer"] == {"symbol": "BBB", "gain_pct": -20.0}


def test_annualized_return():
    assert finance.annualize(2.0, 1.0) == 100.0
    assert finance.annualize(1.5, 0.1) is None  # period too short


def test_missing_price_is_never_estimated():
    perf = finance.compute_performance(POSITIONS, {"AAA": PRICES["AAA"], "BBB": None}, TODAY)
    assert perf["missing_prices"] == ["BBB"]
    assert perf["total_invested"] == 1000.0  # BBB excluded from totals


def test_no_price_at_all():
    perf = finance.compute_performance(POSITIONS, {"AAA": None, "BBB": None}, TODAY)
    assert perf["available"] is False


# ---- verification of the report's percentages --------------------------
@pytest.fixture
def allowed():
    facts = finance.build_fact_sheet(POSITIONS, PRICES, TODAY)
    return finance.collect_allowed(facts, "The index fell 3.5% in December.")


def test_real_figures_are_accepted(allowed):
    text = "AAA gained +50.00% and BBB lost 20%. The total gain is 15.0%."
    assert finance.find_unsupported_percentages(text, allowed) == []


def test_rounding_is_accepted(allowed):
    assert finance.find_unsupported_percentages("Energy is 50% of the portfolio.", allowed) == []


def test_invented_figure_is_detected(allowed):
    bad = finance.find_unsupported_percentages("AAA is up 73.4% and BBB is down 20%.", allowed)
    assert bad == ["73.4%"]


def test_web_figure_from_notes_is_accepted(allowed):
    assert finance.find_unsupported_percentages("Markets fell 3.5% in December [1].", allowed) == []


def test_strip_removes_only_bad_sentences(allowed):
    text = "AAA is up 50%. Analysts expect 99.9% growth. BBB is down 20%."
    cleaned = finance.strip_unsupported(text, allowed)
    assert "99.9" not in cleaned
    assert "AAA is up 50%." in cleaned and "BBB is down 20%." in cleaned


# ---- assembly ----------------------------------------------------------
def test_placeholders_are_replaced():
    facts = finance.build_fact_sheet(POSITIONS, PRICES, TODAY)
    text = f"## Portfolio Overview\n{finance.HOLDINGS_PLACEHOLDER}\n## Performance Analysis\n{finance.PERFORMANCE_PLACEHOLDER}"
    report = finance.assemble_report(text, facts)
    assert "{{" not in report
    assert "| AAA |" in report and "not financial advice" in report


def test_tables_are_appended_if_model_forgets_them():
    facts = finance.build_fact_sheet(POSITIONS, PRICES, TODAY)
    report = finance.assemble_report("## Conclusion\nDone.", facts)
    assert "Appendix: holdings" in report and "Appendix: performance" in report


# ---- verification of cited sources ---------------------------------------
NOTES = "- Spending jumps [1]\n[1] Big Tech spends (2026) - https://example.com/a-1"


def test_known_url_is_accepted():
    assert finance.find_unknown_urls("See https://example.com/a-1.", NOTES) == []


def test_invented_url_is_detected_and_its_line_removed():
    text = "Good line\n1. Fake - https://fake.org/x\nOther line"
    bad = finance.find_unknown_urls(text, NOTES)
    assert bad == ["https://fake.org/x"]
    cleaned = finance.remove_lines_containing(text, bad)
    assert "fake.org" not in cleaned and "Good line" in cleaned and "Other line" in cleaned


def test_odd_citation_markers_are_normalized():
    raw = "Spending grows \u30102\u2020Big Tech set to spend, 2026, https://x.com\u3011 fast."
    assert finance.normalize_citations(raw) == "Spending grows [2] fast."


# ---- stricter checks and rebalancing hints -------------------------------
def test_integer_percentage_must_be_exact():
    allowed = [22.14, 13.04]
    assert finance.find_unsupported_percentages("Healthcare is below 22% of capital.", allowed) == ["22%"]
    assert finance.find_unsupported_percentages("Healthcare is 22.14% of capital.", allowed) == []
    assert finance.find_unsupported_percentages("Healthcare is 22.1% of capital.", allowed) == []


def test_strip_drops_a_whole_list_item(allowed):
    text = "Intro line.\n1. Trim AAA to 10.5% of the portfolio. This reduces risk.\n2. Keep BBB."
    cleaned = finance.strip_unsupported(text, allowed)
    assert "Trim AAA" not in cleaned and "This reduces risk" not in cleaned
    assert "2. Keep BBB." in cleaned


def test_concentration_by_value_is_reported():
    perf = finance.compute_performance(POSITIONS, PRICES, TODAY)
    assert perf["largest_position_by_value"] == {"symbol": "AAA", "weight_pct": 65.22}
    assert perf["largest_sector_by_value"]["sector"] == "Technology"
    assert perf["top3_weight_pct"] == 100.0
    assert perf["concentration_level"] == "high"


def test_risk_flags_point_to_overweight_items_and_gaps():
    facts = finance.build_fact_sheet(POSITIONS, PRICES, TODAY)
    flags = facts["risk_flags"]
    assert [p["symbol"] for p in flags["overweight_positions"]] == ["AAA", "BBB"]  # 65.22% and 34.78%, both above 25%
    assert [s["sector"] for s in flags["overweight_sectors"]] == ["Technology"]
    assert "Utilities" in flags["sectors_not_held"]
    assert "Technology" not in flags["sectors_not_held"]


def test_odd_bracket_markers_are_removed():
    assert finance.normalize_citations("No source \u3010no recent source found\u3011.") == "No source ."


def test_numeric_citations_are_kept_as_plain_brackets():
    raw = "Tech spend rises \u30103\u3011 and MSFT slipped \u30102\u2020Title, https://x.com\u3011."
    assert finance.normalize_citations(raw) == "Tech spend rises [3] and MSFT slipped [2]."


def test_zero_citation_is_dropped():
    assert finance.normalize_citations("no source \u30100\u3011.") == "no source ."


def test_largest_sector_contributor_is_in_dollars():
    perf = finance.compute_performance(POSITIONS, PRICES, TODAY)
    assert perf["largest_sector_contributor"] == {"sector": "Technology", "gain": 500.0}


def test_tracking_parameters_are_removed_from_urls():
    url = "https://finance.yahoo.com/quote/JPM?.tsrc=fin-srch&chain_id=abc&global_content=%7B%22x%22%7D&p=JPM"
    assert finance.clean_tracking_params(f"See {url} now") == "See https://finance.yahoo.com/quote/JPM?p=JPM now"
    clean = "https://example.com/a?id=5"
    assert finance.clean_tracking_params(clean) == clean


# ---- rule-based recommendations ------------------------------------------
def test_recommendations_follow_the_flags():
    facts = finance.build_fact_sheet(POSITIONS, PRICES, TODAY)
    recs = finance.build_recommendations(facts)
    titles = [r["title"] for r in recs]
    assert "Trim AAA" in titles and "Reduce Technology exposure" in titles
    assert "Diversify into a sector not held" in titles
    assert 3 <= len(recs) <= 6
    aaa = next(r for r in recs if r["title"] == "Trim AAA")
    assert "925.00" in aaa["text"]  # 1500 - 25% of 2300


def test_no_trade_advice_when_nothing_is_overweight():
    positions = [
        {"symbol": s, "sector": f"Sector{i}", "quantity": 1, "purchase_price": 100.0,
         "total_invested": 100.0, "purchase_date": "2022-01-01"}
        for i, s in enumerate(["A", "B", "C", "D", "E"])
    ]
    prices = {s: {"price": 100.0, "date": "2026-12-18"} for s in "ABCDE"}
    recs = finance.build_recommendations(finance.build_fact_sheet(positions, prices, TODAY))
    assert recs[0]["title"] == "Keep the current allocation"
    assert not any(r["title"].startswith("Trim") for r in recs)


def test_recommendations_placeholder_is_replaced():
    facts = finance.build_fact_sheet(POSITIONS, PRICES, TODAY)
    text = f"## Recommendations\n{finance.RECOMMENDATIONS_PLACEHOLDER}\nBecause concentration is high."
    report = finance.assemble_report(text, facts)
    assert "{{" not in report and "1. **Trim AAA**" in report