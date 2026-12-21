"""Runs the report-writing node with a fake LLM: no API key, no network."""
import os
import sys
from pathlib import Path

os.environ.setdefault("GROQ_API_KEY", "test")
os.environ.setdefault("TAVILY_API_KEY", "test")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import finance  # noqa: E402
import portfolio_agents as pa  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

POSITIONS = [
    {"symbol": "AAA", "sector": "Technology", "quantity": 10, "purchase_price": 100.0,
     "total_invested": 1000.0, "purchase_date": "2022-01-01"},
    {"symbol": "BBB", "sector": "Energy", "quantity": 20, "purchase_price": 50.0,
     "total_invested": 1000.0, "purchase_date": "2023-01-01"},
]
PRICES = {"AAA": {"price": 150.0, "date": "2026-12-18"}, "BBB": {"price": 40.0, "date": "2026-12-18"}}


class FakeLLM:
    """First draft contains an invented figure; the revision fixes it."""

    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            body = "AAA soared 73.4% and BBB lost 20%."
        else:
            body = "AAA gained 50% and BBB lost 20%."
        return AIMessage(content=(
            f"## Portfolio Overview\n{finance.HOLDINGS_PLACEHOLDER}\n"
            f"## Performance Analysis\n{body}\n{finance.PERFORMANCE_PLACEHOLDER}"
        ))


def test_writer_revises_and_saves(tmp_path, monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(pa, "llm", fake)
    monkeypatch.setattr(pa, "REPORT_FILE", tmp_path / "report.md")
    pa.RUN.clear()
    pa.RUN["positions"] = POSITIONS
    pa.RUN["facts"] = finance.build_fact_sheet(POSITIONS, PRICES)

    state = {"messages": [HumanMessage(content="Analyze p.json")]}
    result = pa.doc_writer_node(state)

    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert fake.calls == 2  # one draft + one revision
    assert "73.4" not in report and "AAA gained 50%" in report
    assert "| AAA |" in report  # table inserted by Python
    assert result.goto == "team_supervisor"
    assert "1 unsupported" in result.update["messages"][0].content


def test_writer_without_portfolio_reports_error():
    pa.RUN.clear()
    result = pa.doc_writer_node({"messages": [HumanMessage(content="x")]})
    assert "ERROR" in result.update["messages"][0].content


def test_graph_has_expected_nodes():
    nodes = set(pa.graph.get_graph().nodes)
    assert {"team_supervisor", "read_portfolio_agent", "search_agent", "doc_writer_agent"} <= nodes


def _state(*names, error=None):
    msgs = [HumanMessage(content="Analyze p.json")]
    for n in names:
        body = "ERROR: boom" if n == error else "done"
        msgs.append(HumanMessage(content=f"[{n}] {body}", name=n))
    return {"messages": msgs}


def test_fallback_route_follows_the_required_order():
    assert pa.fallback_route(_state()) == "read_portfolio_agent"
    assert pa.fallback_route(_state("read_portfolio_agent")) == "search_agent"
    assert pa.fallback_route(_state("read_portfolio_agent", "search_agent")) == "doc_writer_agent"
    assert pa.fallback_route(_state("read_portfolio_agent", "search_agent", "doc_writer_agent")) == "FINISH"


def test_fallback_route_stops_on_error():
    assert pa.fallback_route(_state("read_portfolio_agent", error="read_portfolio_agent")) == "FINISH"


def test_supervisor_uses_fallback_when_llm_is_rate_limited(monkeypatch):
    class Boom:
        def with_structured_output(self, *a, **k):
            return self

        def invoke(self, *a, **k):
            raise RuntimeError("Error code: 413 request too large")

    monkeypatch.setattr(pa, "llm", Boom())
    result = pa.team_supervisor(_state("read_portfolio_agent"))
    assert result.goto == "search_agent"


def test_supervisor_never_repeats_an_agent_that_already_answered(monkeypatch):
    class Loop:
        def with_structured_output(self, *a, **k):
            return self

        def invoke(self, *a, **k):
            return {"next": "read_portfolio_agent"}  # the LLM wants to loop

    monkeypatch.setattr(pa, "llm", Loop())
    result = pa.team_supervisor(_state("read_portfolio_agent"))
    assert result.goto == "search_agent"