# Multi-Agent Portfolio Analyst (LangGraph)

A multi-agent investment portfolio analyst built with **LangGraph**, **Groq** and **Tavily**. It reads an investment portfolio, retrieves market prices and recent financial news, calculates portfolio performance, and generates a structured, verified report.

> Mini Project 3: Implementing Multi-Agent Systems Using LangGraph.  
> Educational project. **Not financial advice.**

![LangGraph architecture: the supervisor routes tasks to three specialized agents](docs/graph.png)

## Architecture

A **supervisor** coordinates three specialized agents. It selects one agent at a time, and each agent returns control to the supervisor after completing its task.

| Agent | Role | Tools |
|---|---|---|
| `team_supervisor` | Chooses the next agent or `FINISH` using structured output | None |
| `read_portfolio_agent` | Reads and validates the portfolio JSON and summarizes allocation | `read_portfolio` |
| `search_agent` | Retrieves market prices, calculates performance and searches recent financial news | `portfolio_performance`, `tavily_tool` |
| `doc_writer_agent` | Writes, verifies and saves the final report | None |

**Model:** `openai/gpt-oss-120b` through Groq.

The generated report contains:
- Introduction and market overview
- Portfolio Overview
- Investment Strategy
- Performance Analysis
- Recommendations
- Conclusion
- References

## How the Agents Interact

All agents communicate through a shared LangGraph state managed by the supervisor.

For a complete portfolio analysis, the workflow follows this sequence:

1. `team_supervisor` → `read_portfolio_agent`: reads and validates the portfolio.
2. `team_supervisor` → `search_agent`: retrieves prices, calculates performance and searches market news.
3. `team_supervisor` → `doc_writer_agent`: writes, verifies and saves the report.
4. `team_supervisor` → `FINISH`: ends the workflow.

For simpler requests, the supervisor can choose a shorter execution path.

## Communication and Coordination

- **Shared state:** All agents use the same LangGraph `MessagesState`.
- **Agent identification:** Each worker identifies its responses with an agent-name prefix.
- **Focused tasks:** Each agent receives a specific instruction to prevent it from doing another agent's job.
- **Shared run data:** Portfolio positions, prices and financial facts are stored in Python (`RUN` in `portfolio_agents.py`) rather than repeatedly included in prompts.
- **Control flow:** The supervisor routes execution using LangGraph `Command(goto=...)`. Workers return control to the supervisor after completing their tasks.

## Decision-Making and Reliability

The main principle is: **the model proposes, the code verifies.**

### Supervisor Routing

The supervisor uses structured output to choose the next agent or finish the workflow.

The required order for a complete report is:

`read_portfolio_agent` → `search_agent` → `doc_writer_agent`

A deterministic fallback handles supervisor failures, such as rate limits or invalid structured output. It follows the same required order and stops when an error occurs.

A message limit prevents infinite execution loops.

### Financial Calculations

Calculations are performed in Python in `finance.py`, not by the language model.

The application calculates:
- Portfolio allocation and position weights
- Total invested capital
- Current portfolio value
- Profit and loss
- Percentage returns
- Annualized returns
- Best and worst performing positions
- Sector allocation and concentration

When a market price is unavailable, it is reported as unavailable rather than estimated.

### Report Verification

The generated report is checked before being saved.

- Percentages must be supported by the portfolio fact sheet or research notes.
- URLs must come from the research notes.
- Unsupported figures and links are detected.
- If unsupported content is found, the writer receives one revision.
- Any remaining unsupported content is removed.

### Rate-Limit Handling

Groq rate-limit errors are handled with waiting and retries, helping the application complete its workflow without immediately crashing.

## Benefits of the Multi-Agent Architecture

- **Separation of responsibilities:** Each agent has a specific role.
- **Reliable calculations:** Financial calculations are handled by Python.
- **Specialization:** Agents receive only the tools and instructions they need.
- **Verification:** Generated financial figures and URLs are checked.
- **Resilience:** Fallback routing and retry mechanisms improve reliability.
- **Extensibility:** Additional agents, such as risk or ESG analysts, can be added.
- **Trade-off:** A multi-agent system requires more model calls and can take longer than a single-agent solution.

## Project Structure

```text
.
├── portfolio_agents.py       # LangGraph application and agents
├── finance.py                # Financial calculations and verification
├── generate_graph.py         # Generates the graph diagram
├── portfolio.json            # Sample investment portfolio
├── tests/                    # Offline automated tests
├── docs/
│   ├── graph.png             # Graph visualization
│   └── graph.mmd              # Mermaid graph definition
├── examples/
│   └── portfolio_report.md   # Example generated report
├── article/                  # dev.to article draft
├── video/                    # Video script
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .gitignore
└── README.md
```

## Portfolio Format

The application reads a JSON file containing portfolio positions.

Example:

```json
[
  {
    "symbol": "AAPL",
    "sector": "Technology",
    "quantity": 13,
    "purchase_price": 150.57,
    "total_invested": 1957.41,
    "purchase_date": "2022-03-12"
  }
]
```

Each position contains:
- `symbol`: Stock ticker.
- `sector`: Company sector.
- `quantity`: Number of shares.
- `purchase_price`: Purchase price per share.
- `total_invested`: Total amount invested.
- `purchase_date`: Purchase date in `YYYY-MM-DD` format.

## Setup

### 1. Get API Keys

You need two API keys:

- [Groq API Key](https://console.groq.com/keys)
- [Tavily API Key](https://app.tavily.com)

Market prices are retrieved through Yahoo Finance using `yfinance`; no separate API key is required.

### 2. Install Dependencies

Create and activate a virtual environment.

**Windows PowerShell:**

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
```

Never commit your `.env` file or publish your API keys.

## Run the Application

Run the analysis using the default portfolio:

```bash
python portfolio_agents.py
```

Or provide another portfolio JSON file:

```bash
python portfolio_agents.py my_portfolio.json
```

The application runs the agents, generates the analysis and saves the final report to:

```text
portfolio_report.md
```

An example report is available in `examples/portfolio_report.md`.

A real execution can take a few minutes depending on the Groq rate limits and the time required to retrieve market data and news.

## Tests and Graph Generation

Install the development dependencies:

```bash
pip install -r requirements-dev.txt
```

Run the offline test suite:

```bash
python -m pytest -v
```

**Current test result: 39 passed.**

The tests cover:
- Portfolio loading and validation
- Portfolio allocation and weights
- Performance calculations and annualized returns
- Missing market prices
- Percentage verification and detection of invented figures
- URL verification
- Recommendations
- Report generation and cleanup
- Writer and supervisor workflows using a fake model

The tests run offline and do not require API keys.

### Generate the LangGraph Diagram

Run:

```bash
python generate_graph.py
```

The script generates:

- `docs/graph.mmd`: Mermaid graph definition.
- `docs/graph.png`: Graph image, when the Mermaid image service is reachable.

The Mermaid file can also be pasted into [Mermaid Live Editor](https://mermaid.live) to export the diagram.

## Known Limitations

- Percentages and URLs are verified automatically, but the application does not fully verify whether a cited web source supports every qualitative statement.
- Only selected numerical information is checked automatically; the economic quality of recommendations is not guaranteed.
- Amounts are assumed to be in US dollars. Currency conversion is not implemented.
- Dividends, transaction fees and taxes are not included.
- Purchase prices should be adjusted for stock splits when necessary.
- Yahoo Finance data, accessed through `yfinance`, is unofficial and may be temporarily unavailable.
- The application is educational and does not provide financial advice.

## Possible Improvements

- A web interface for portfolio uploads and report visualization.
- A dedicated risk-analysis agent for volatility and correlation.
- A human approval step before saving the final report.
- Additional financial indicators and risk metrics.
- Support for multiple currencies.

## Disclaimer

This project is for educational purposes only. It is not financial advice and should not be used as the sole basis for investment decisions.
