# Video script (about 4 minutes, English)

Speaking speed: about 130 words per minute. The script below is about 520 words, so it fits in 4 minutes. Practice once and time yourself.

---

## 0:00 – 0:25 | Introduction (face or title slide)

"Hello, I'm [Your Name]. In this video I present my Mini Project 3: a multi-agent application built with LangGraph that analyzes an investment portfolio and writes a report automatically."

## 0:25 – 0:55 | The problem (slide)

"Managing a portfolio is hard. You have to read your positions, follow market trends, and then write recommendations. These are three different jobs. So instead of one big prompt, I use a team of specialized agents."

## 0:55 – 1:50 | Architecture (show the diagram from the README)

"The application is a graph. At the center there is a supervisor. Around it, three agents.

The read portfolio agent reads a JSON file and computes the total invested and the weight of each sector.

The search agent uses the Tavily tool to find current market information on the web.

The doc writer agent writes a structured report: introduction, portfolio overview, strategy, performance analysis, recommendations, conclusion and references.

After each task, the agent sends its result back to the supervisor. The supervisor decides who works next, or finishes. All agents share the same state, which is their communication channel."

## 1:50 – 2:40 | Code (show portfolio_agents.py)

"Here is the supervisor. It is an LLM from Groq, forced to answer with a strict format: the name of the next agent, or FINISH. LangGraph uses this decision to route the execution with the Command object.

Here are the workers. Each one is a ReAct agent, which means an LLM plus tools. For example, the search agent has the Tavily tool.

An important detail: each worker receives a focused task. Without it, my first version failed: one agent did the whole job alone and the others never ran."

## 2:40 – 3:25 | Live demo (screen recording of the terminal)

"Let's run it. The supervisor starts and calls the read portfolio agent. It returns five positions, and a total of 11,518 invested, with 41 percent in technology.

Then the search agent retrieves recent market news with sources.

Finally the doc writer produces the report and saves it as a Markdown file. Here it is, with all the sections and the references."

(Tip: speed up the waiting time in your video editor.)

## 3:25 – 3:50 | Benefits (slide)

"Why multi-agent? First, specialization: each agent has a short, precise prompt. Second, flexibility: adding a new agent just means adding a node. Third, efficiency: only the needed agents are called."

## 3:50 – 4:00 | Conclusion

"Thank you for watching. The code is on GitHub, and I wrote an article on dev.to. The links are in the description."

---

## Recording checklist

- Record the screen with OBS Studio, Zoom or Loom.
- Show: title slide, architecture diagram, code, terminal demo, final report.
- Keep it under 4:00 (aim for 3:50).
- Check the audio, then upload to YouTube (unlisted) or the platform requested.
