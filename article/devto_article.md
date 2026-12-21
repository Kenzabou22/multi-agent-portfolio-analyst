---
title: "Building a Multi-Agent Portfolio Analyst with LangGraph, Groq and Tavily"
published: false
description: "How I built a multi-agent investment portfolio analyst using LangGraph, Groq and Tavily, with automated calculations and report verification."
tags: ai, python, langgraph, tutorial
---

# Building a Multi-Agent Portfolio Analyst with LangGraph, Groq and Tavily

Analyzing an investment portfolio involves several tasks: reading positions, retrieving market data, understanding recent financial news, calculating performance, and writing a report.

Instead of asking one language model to do everything, I built a **multi-agent system** using **LangGraph**, **Groq** and **Tavily**.

The idea is simple: give each agent a specific responsibility and let a supervisor coordinate the workflow.

> Educational project. Not financial advice.

**Code:** [GitHub repository](YOUR_GITHUB_LINK)

## The Idea

The application is organized around four agents:

- **`read_portfolio_agent`** reads and validates a JSON portfolio and calculates its allocation.
- **`search_agent`** retrieves market prices, calculates performance and searches for recent financial news.
- **`doc_writer_agent`** writes and verifies the final Markdown report.
- **`team_supervisor`** coordinates the agents and decides which one should run next.

Each agent has a focused task. The supervisor controls the execution order.

## The Portfolio Input

The application reads a portfolio from a JSON file.

For example:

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

This makes it possible to analyze different portfolios without changing the Python code.

## How LangGraph Fits

LangGraph represents the application as a graph.

Each agent is a node, and the edges define how execution moves between agents.

The workflow looks like this:

```text
START
  |
  v
Supervisor
  |
  +----> Read Portfolio Agent
  |              |
  |              v
  |          Supervisor
  |
  +----> Search Agent
  |              |
  |              v
  |          Supervisor
  |
  +----> Document Writer Agent
                 |
                 v
             Supervisor
                 |
                 v
                END
```

The agents share a common `MessagesState`. This allows the supervisor to track what has already been completed.

## The Supervisor

The supervisor is responsible for selecting the next agent.

It uses structured output to ensure that its decision follows a predefined format.

For example, the router can be defined using a `TypedDict`:

```python
class Router(TypedDict):
    next: Literal[
        "search_agent",
        "read_portfolio_agent",
        "doc_writer_agent",
        "FINISH"
    ]
```

The supervisor uses the model's decision to route execution with LangGraph's `Command(goto=...)`.

The expected order for a complete portfolio analysis is:

```text
read_portfolio_agent
        |
        v
   search_agent
        |
        v
 doc_writer_agent
        |
        v
      FINISH
```

A deterministic fallback is also implemented. If the supervisor encounters an error, such as a rate limit or invalid structured output, the fallback follows the required order and stops if an agent reports an error.

## The Specialized Workers

Each worker has a specific responsibility and receives a focused task.

The portfolio reader validates the input and summarizes the positions.

The search agent retrieves market data and recent financial news.

The document writer receives the collected facts and research notes. It does not independently calculate portfolio performance.

This separation helps prevent one agent from doing all the work.

## Financial Calculations: Python, Not the LLM

One important design decision was to keep financial calculations outside the language model.

The `finance.py` module handles:

- Portfolio weights
- Total invested capital
- Current market value
- Profit and loss
- Percentage returns
- Annualized returns
- Best and worst performing positions
- Sector allocation

This makes the numerical results deterministic and easier to test.

If a market price is unavailable, the application reports it as unavailable rather than inventing an estimate.

## Report Verification

Language models can generate convincing but unsupported information. This is particularly problematic in a financial context.

To reduce this risk, I added a verification step.

The application checks:

1. Whether percentages in the report are supported by the portfolio fact sheet or research notes.
2. Whether URLs are present in the research notes.
3. Whether unsupported figures or links need to be removed.

If unsupported content is detected, the writer gets one opportunity to revise the report. Any unsupported content that remains is removed before the final report is saved.

The goal is not to guarantee that every financial interpretation is correct, but to make the numerical output more controlled and transparent.

## Lessons Learned

Building this project helped me understand several practical challenges of multi-agent systems.

### 1. One Agent Was Doing Everything

Initially, I gave one agent a broad instruction to analyze the portfolio, search for news and write the report.

It tried to do everything itself.

The solution was to give each agent a narrow responsibility and force the supervisor to follow the required workflow.

### 2. Model Availability Can Change

One of my initial model choices returned a 404 error because the model was no longer available.

I learned to check the provider's current model list rather than relying on older tutorials.

### 3. LLMs Do Not Always Follow Structured Formats

Sometimes the supervisor did not return the expected structured output.

I added error handling and a deterministic fallback so that the graph could still follow a controlled execution path.

### 4. Agents Can Invent Information

A model can generate unsupported figures, dates or other details.

I addressed this by limiting the information available to each agent and adding a verification step before saving the report.

## Results

The application generates a structured Markdown report containing:

- Market overview
- Portfolio allocation
- Investment strategy
- Performance analysis
- Recommendations
- Conclusion
- References

The project also includes an offline test suite.

**Current test status: 39 passed.**

The tests cover portfolio validation, financial calculations, missing prices, invented percentage detection, URL verification, recommendations and the multi-agent workflow using a fake model.

## Why Use a Multi-Agent Architecture?

There are several benefits:

- **Separation of concerns:** Each agent has a specific responsibility.
- **Specialization:** Agents receive focused instructions and only the tools they need.
- **Coordination:** A supervisor controls the workflow.
- **Verification:** Important numerical information is checked before the report is saved.
- **Extensibility:** New agents can be added for risk analysis, ESG analysis or other tasks.

The main trade-off is that multiple agents require more model calls and can increase execution time compared with a single-agent approach.

## Next Steps

Possible improvements include:

- A web interface for uploading portfolios and viewing reports.
- A dedicated risk-analysis agent for volatility and correlation.
- A human validation step before the final report is saved.
- Additional financial indicators and risk metrics.

## Conclusion

This project was a practical way to explore how LangGraph can coordinate multiple specialized agents.

The biggest lesson was that a multi-agent system is not simply several LLMs working together. It needs clear responsibilities, controlled communication, reliable calculations and verification.

Thanks for reading! Feedback and suggestions are welcome.

> This project is educational and does not provide financial advice.
