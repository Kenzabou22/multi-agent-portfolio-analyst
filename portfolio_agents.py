r"""
Mini Project 3 - Multi-agent portfolio analyst with LangGraph

Architecture (supervisor pattern):

                    START
                      |
                 team_supervisor  <----------------+
                /       |        \                 |
     search_agent  read_portfolio_agent  doc_writer_agent
                \       |        /                 |
                 +------+--------+-----------------+
                      |
                     END (when the supervisor answers "FINISH")

Principle: the model proposes, the code verifies.
  - All numbers (weights, gains, returns) are computed in Python (finance.py).
  - The report's percentages are checked against those numbers.
"""
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from typing_extensions import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command

import finance

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")  # reads GROQ_API_KEY and TAVILY_API_KEY

REPORT_FILE = BASE_DIR / "portfolio_report.md"
REPORT_LANGUAGE = "English"

try:  # avoids encoding errors in some Windows consoles
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# --------------------------------------------------------------------------
# 1. LLM (Groq, free tier) and shared run data
# --------------------------------------------------------------------------
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

# Data of the current run, shared between tools and nodes (one run at a time).
# Keeps the heavy numeric data out of the prompts (the Groq free tier is limited
# to 8000 tokens per minute).
RUN: dict = {}


def ensure_facts():
    """Fact sheet of the loaded portfolio (prices fetched once, then cached)."""
    if "facts" in RUN:
        return RUN["facts"]
    positions = RUN.get("positions")
    if not positions:
        return None
    prices = finance.fetch_prices([p["symbol"] for p in positions])
    RUN["facts"] = finance.build_fact_sheet(positions, prices)
    return RUN["facts"]


def with_retry(fn, label: str):
    """Calls fn(); waits and retries on Groq rate limits. Returns (result, error)."""
    for attempt in range(3):
        try:
            return fn(), None
        except Exception as e:
            msg = str(e)
            if "413" in msg:  # the request itself is too big: waiting is useless
                return None, f"request too large for the Groq quota ({label})"
            if "429" in msg or "rate_limit" in msg:
                print(f"[{label}] Groq rate limit, waiting 25 s (try {attempt + 1}/3)...")
                time.sleep(25)
                continue
            return None, f"{type(e).__name__} in {label}"
    return None, f"Groq rate limit persists ({label})"


# --------------------------------------------------------------------------
# 2. TOOLS
# --------------------------------------------------------------------------
# Web search tool required by the assignment (few, recent results = fewer tokens)
tavily_tool = TavilySearch(max_results=3, topic="finance", time_range="year", search_depth="basic")


@tool
def read_portfolio(path: str) -> str:
    """Read and validate the portfolio JSON file at `path`.
    Returns the number of positions, total invested, holdings and sector weights."""
    file = Path(path)
    if not file.exists():
        file = BASE_DIR / Path(path).name  # the LLM may invent a path: look next to the script
    try:
        positions = finance.load_portfolio(file)
    except finance.PortfolioError as e:
        return f"ERROR: {e}"
    RUN.clear()
    RUN["positions"] = positions
    RUN["path"] = str(file)
    return json.dumps(finance.summarize(positions), ensure_ascii=False, separators=(",", ":"))


@tool
def portfolio_performance() -> str:
    """Fetch the latest prices (Yahoo Finance) for the loaded portfolio and return gains,
    annualized returns and best/worst performers. Takes no argument."""
    facts = ensure_facts()
    if facts is None:
        return "ERROR: no portfolio loaded. read_portfolio must run first."
    return json.dumps(facts["performance"], ensure_ascii=False, separators=(",", ":"))


# --------------------------------------------------------------------------
# 3. WORKER AGENTS (ReAct agents = LLM + tools)
# --------------------------------------------------------------------------
read_portfolio_agent_executor = create_react_agent(
    llm,
    tools=[read_portfolio],
    prompt=(
        "You are a portfolio reading agent. Use the read_portfolio tool with the path given "
        "by the user and report the data clearly. Never invent data and never ask the user "
        "questions: call the tool, and if it returns an error, simply report the error."
    ),
)

search_agent_executor = create_react_agent(
    llm,
    tools=[portfolio_performance, tavily_tool],
    prompt=(
        "You are a financial research agent. You get market prices and performance with "
        "portfolio_performance, and recent market news with tavily_tool. Always cite sources "
        "with their URL and never invent information."
    ),
)

REPORT_OUTLINE = """
**Introduction on market landscape**
**Portfolio Overview**
**Investment Strategy**
**Performance Analysis**
**Recommendations**
**Conclusion**

**References**
"""

WRITER_PROMPT = (
    f"You are a financial report writer. Write in {REPORT_LANGUAGE}, with markdown, following "
    f"EXACTLY this outline (one '##' heading per item):\n{REPORT_OUTLINE}\n"
    "STRICT RULES:\n"
    "1. Use ONLY the numbers of the FACT SHEET. Never compute, estimate or invent a figure, "
    "target, benchmark or currency. Copy percentages exactly as given, always with their decimals "
    "(write 22.14%, never 22%).\n"
    "2. Market statements must come from the RESEARCH NOTES and cite their source as [n] "
    "(same numbers as in the notes). Do not use outside knowledge about the market.\n"
    f"3. In 'Portfolio Overview' write the line {finance.HOLDINGS_PLACEHOLDER} on its own, and in "
    f"'Performance Analysis' write the line {finance.PERFORMANCE_PLACEHOLDER} on its own. They are "
    "replaced by tables: do NOT write tables yourself.\n"
    "4. Concentration TODAY is described with the 'performance' fields (largest_position_by_value, "
    "largest_sector_by_value, top3_weight_pct, concentration_level). The 'summary' fields describe "
    "the cost at purchase: say which basis you use and never mix them in one comparison.\n"
    f"5. 'Recommendations': write the line {finance.RECOMMENDATIONS_PLACEHOLDER} on its own: it is "
    "replaced by a list of actions decided by rules in Python. Do NOT write your own list. After "
    "it, write 2 to 3 sentences explaining the overall rationale with exact figures of the "
    "fact sheet. Never mention 'risk_flags', 'fact sheet' or field names in the report.\n"
    "6. If prices are unavailable, say so and do not discuss performance.\n"
    "7. 'References': list only the sources you cited, with URL.\n"
    "8. Attribute to a source ONLY what the RESEARCH NOTES literally say; if the notes do not "
    "support a statement, do not make it. Cite as [n] only: never paste titles or URLs in the body.\n"
    "9. Recommendations must be consistent with each other and with the data: never advise both "
    "to reduce and to increase the same exposure. When discussing weights today, use the "
    "market-value weights ('performance' part) and say which basis you use (cost or market value).\n"
    "10. A positive gain is never a loss: call the lowest one the 'weakest performer'.\n"
    "11. Write complete sentences: every recommendation must stand alone.\n"
    "12. 'Performance Analysis': right after the table line, write 4 to 6 sentences commenting it "
    "(total gain, annualized return, best and weakest performer, the sector that contributed most), "
    "with exact figures.\n"
    "13. 'Investment Strategy': describe the OBSERVED allocation (positions, sectors, cost weights, "
    "purchase period). Never state the investor's intentions, goals or style as facts: use wording "
    "like 'the allocation suggests'.\n"
    "14. Do not label a sector or holding as 'growth' or 'defensive' unless a research note says so.\n"
    "15. 'Conclusion': explain what drove the gain with 'largest_contributor' and "
    "'largest_sector_contributor' (dollar gains), and mention the best percentage performer separately."
)

# --------------------------------------------------------------------------
# 4. SUPERVISOR: decides which agent works next (or finishes)
# --------------------------------------------------------------------------
MEMBERS = ["search_agent", "read_portfolio_agent", "doc_writer_agent"]


class Router(TypedDict):
    """Supervisor decision: next agent to call, or FINISH."""
    next: Literal["search_agent", "read_portfolio_agent", "doc_writer_agent", "FINISH"]


SUPERVISOR_PROMPT = f"""You are the supervisor of a team of 3 agents: {MEMBERS}.
- read_portfolio_agent: reads and validates a portfolio JSON file.
- search_agent: gets market prices/performance and searches recent market news.
- doc_writer_agent: writes, verifies and saves the final report.

Rules:
1. If the user gives a portfolio path and no portfolio has been read yet -> read_portfolio_agent.
2. If market context is needed and there is none yet -> search_agent.
3. When enough information is available and a report is requested -> doc_writer_agent.
4. For a simple question (e.g. only a market question), call only the useful agent.
5. For a full report request, the REQUIRED order is:
   read_portfolio_agent -> search_agent -> doc_writer_agent -> FINISH.
   Only FINISH after [doc_writer_agent] has answered.
   Agent messages start with [agent_name]: use it to see who already worked.
6. If an agent reports an error or asks a question -> FINISH.
Never call again an agent whose work is already done."""

MAX_MESSAGES = 25  # safety net against infinite loops


def _condensed(state: MessagesState) -> list:
    """Short view of the conversation for the supervisor: it only needs to know WHO
    already answered, not the full content (saves tokens on the Groq free tier)."""
    msgs = state["messages"]
    return [msgs[0]] + [HumanMessage(content=m.content[:300]) for m in msgs[1:]]


def fallback_route(state: MessagesState) -> str:
    """Deterministic routing used when the LLM supervisor cannot answer
    (rate limit, invalid format): read -> search -> write -> FINISH, stop on error."""
    replies = [m for m in state["messages"] if getattr(m, "name", None) in MEMBERS]
    if any(m.content.startswith(f"[{m.name}] ERROR") for m in replies):
        return "FINISH"
    done = {m.name for m in replies}
    for agent in ("read_portfolio_agent", "search_agent", "doc_writer_agent"):
        if agent not in done:
            return agent
    return "FINISH"


def team_supervisor(
    state: MessagesState,
) -> Command[Literal["search_agent", "read_portfolio_agent", "doc_writer_agent", "__end__"]]:
    if len(state["messages"]) > MAX_MESSAGES:
        return Command(goto=END)

    messages = [SystemMessage(content=SUPERVISOR_PROMPT)] + _condensed(state)
    decision, error = with_retry(
        lambda: llm.with_structured_output(Router, method="json_schema").invoke(messages),
        "team_supervisor",
    )
    if error or not decision:
        goto = fallback_route(state)
        print(f"[supervisor] LLM decision unavailable ({error}); rule-based fallback -> {goto}")
    else:
        goto = decision["next"]

    # Guard: never call again an agent that already answered (the LLM sometimes loops)
    done = {m.name for m in state["messages"] if getattr(m, "name", None) in MEMBERS}
    if goto in done:
        better = fallback_route(state)
        print(f"[supervisor] {goto} already answered; overriding with {better}")
        goto = better
    return Command(goto=END if goto == "FINISH" else goto)


# --------------------------------------------------------------------------
# 5. WORKER NODES: run the agent, then RETURN to the supervisor
# --------------------------------------------------------------------------
MAX_REPLY_CHARS = 4000  # keeps stored replies small (Groq token quota)


def _reply(name: str, content: str) -> Command:
    msg = HumanMessage(content=f"[{name}] {content[:MAX_REPLY_CHARS]}", name=name)
    return Command(update={"messages": [msg]}, goto="team_supervisor")


def make_worker_node(executor, name: str, task: str):
    """`task` = focused instruction added at the end of the conversation, so that the
    agent does ONLY its own job (not the whole user request)."""

    def node(state: MessagesState) -> Command[Literal["team_supervisor"]]:
        messages = state["messages"] + [HumanMessage(content=task)]
        result, error = with_retry(lambda: executor.invoke({"messages": messages}), name)
        if error:
            return _reply(name, f"ERROR: {error}")
        return _reply(name, result["messages"][-1].content)

    return node


def _last_from(state: MessagesState, name: str) -> str:
    for m in reversed(state["messages"]):
        if getattr(m, "name", None) == name:
            return m.content
    return ""


def doc_writer_node(state: MessagesState) -> Command[Literal["team_supervisor"]]:
    """Writes the report, checks its percentages against the Python figures,
    asks for ONE revision if needed, removes what is still unsupported, saves the file."""
    name = "doc_writer_agent"
    facts = ensure_facts()
    if facts is None:
        return _reply(name, "ERROR: no portfolio data available (read_portfolio has not succeeded).")

    request = state["messages"][0].content
    notes = _last_from(state, "search_agent")
    allowed = finance.collect_allowed(facts, notes)

    messages = [
        SystemMessage(content=WRITER_PROMPT),
        HumanMessage(
            content=(
                f"USER REQUEST: {request}\n\n"
                f"FACT SHEET (JSON):\n{json.dumps(facts, ensure_ascii=False, separators=(',', ':'))}\n\n"
                f"RESEARCH NOTES:\n{notes or 'none'}"
            )
        ),
    ]

    text, error = with_retry(lambda: llm.invoke(messages).content, name)
    if error:
        return _reply(name, f"ERROR: {error}")

    # Verification (percentages + URLs), up to 2 revisions, then removal of what is still wrong
    text = finance.normalize_citations(text)
    first_problems = finance.find_unsupported_percentages(text, allowed)
    first_urls = finance.find_unknown_urls(text, notes)
    problems, urls = first_problems, first_urls
    revisions = 0
    for _ in range(2):
        if not problems and not urls:
            break
        complaints = []
        if problems:
            complaints.append(
                "These percentages are not in the FACT SHEET or the RESEARCH NOTES (or are rounded): "
                f"{', '.join(problems)}. Remove them or use the exact figures of the FACT SHEET."
            )
        if urls:
            complaints.append(
                f"These URLs are not in the RESEARCH NOTES: {', '.join(urls)}. Cite only sources from the notes."
            )
        fix = messages + [
            AIMessage(content=text),
            HumanMessage(content=" ".join(complaints) + " Rewrite the COMPLETE report."),
        ]
        new_text, error = with_retry(lambda: llm.invoke(fix).content, name)
        if error:
            break
        text = finance.normalize_citations(new_text)
        revisions += 1
        problems = finance.find_unsupported_percentages(text, allowed)
        urls = finance.find_unknown_urls(text, notes)

    remaining = problems
    if remaining:
        text = finance.strip_unsupported(text, allowed)
    remaining_urls = urls
    if remaining_urls:
        text = finance.remove_lines_containing(text, remaining_urls)

    REPORT_FILE.write_text(finance.assemble_report(finance.clean_tracking_params(text), facts), encoding="utf-8")
    status = (
        f"Report saved to {REPORT_FILE.name}. Verification: {len(first_problems)} unsupported "
        f"percentage(s) and {len(first_urls)} unknown URL(s) in the first draft; "
        f"{revisions} revision(s); {len(remaining)} unsupported percentage(s) and "
        f"{len(remaining_urls)} unknown URL(s) removed afterwards."
    )
    return _reply(name, status)


# --------------------------------------------------------------------------
# 6. GRAPH
# --------------------------------------------------------------------------
builder = StateGraph(MessagesState)
builder.add_node("team_supervisor", team_supervisor)
builder.add_node(
    "read_portfolio_agent",
    make_worker_node(
        read_portfolio_agent_executor,
        "read_portfolio_agent",
        "YOUR ONLY TASK: call read_portfolio with the path given by the user, then reply with "
        "one short line per holding and the totals. Do NOT analyze, do NOT search the web, do NOT "
        "write a report. If the tool returns an error, report it.",
    ),
)
builder.add_node(
    "search_agent",
    make_worker_node(
        search_agent_executor,
        "search_agent",
        f"YOUR ONLY TASK (today is {date.today():%Y-%m-%d}): "
        "step 1, call portfolio_performance (no argument); "
        "step 2, call tavily_tool at most TWICE: query 1 about the holdings of the largest sector, "
        "query 2 about the OTHER sectors and holdings together; "
        f"include the year {date.today().year} in each query. "
        "Then answer in 250 words maximum, in two parts. Part 1, bullets of market context, each "
        "ending with its source number like [1]. Part 2, the source list, one per line: "
        "[n] Title (date) - URL. Rules: use a source ONLY for what its text literally says; if the "
        "results contain nothing about a sector or holding, write 'no recent source found' instead "
        "of guessing; never use a generic quote page for qualitative claims. "
        "Do not repeat performance figures. Do NOT write a report.",
    ),
)
builder.add_node("doc_writer_agent", doc_writer_node)
builder.add_edge(START, "team_supervisor")
graph = builder.compile()


# --------------------------------------------------------------------------
# 7. RUN
#    python portfolio_agents.py                 -> uses portfolio.json
#    python portfolio_agents.py my_portfolio.json
# --------------------------------------------------------------------------
if __name__ == "__main__":
    portfolio_path = sys.argv[1] if len(sys.argv) > 1 else str(BASE_DIR / "portfolio.json")
    query = (
        f"Analyze the portfolio in {portfolio_path}, research the current market context for "
        "its holdings and sectors, then write the full report with recommendations."
    )
    REPORT_FILE.unlink(missing_ok=True)  # never show a report from a previous run
    for step in graph.stream({"messages": [("user", query)]}, stream_mode="updates"):
        for node_name, update in step.items():
            print(f"\n===== {node_name} =====")
            if update and "messages" in update:
                print(update["messages"][-1].content[:1500])

    if REPORT_FILE.exists():
        print("\n" + "=" * 60 + "\nFINAL REPORT\n" + "=" * 60 + "\n")
        print(REPORT_FILE.read_text(encoding="utf-8"))