# Context Management — practical patterns for agentic AI

Small, runnable scripts that keep context tight, state explicit, and token use under control.

---

## What this solves

**Problem**
Chats grow, tool outputs stack up, prompts bloat, quality drops, costs spike.

**Goal**
Keep only the useful bits in-context while retaining recall across long threads and restarts.

**What’s inside**
Six proven patterns with minimal scripts in both plain Python and LangGraph flavors.

---

## Repo layout (your files)

```
.
├─ 01-rolling-summaries.py
├─ 01-rolling-summaries-langgraph.py
├─ 02-checkpoints.py
├─ 02-checkpoints-langraph.py
├─ 03-hot-cold.py
├─ 03-hot-cold-langgraph.py
├─ 04-adaptive-retrieval.py
├─ 04-adaptive-retrieval-langgraph.py
├─ 05-query-expansion.py
├─ 05-query-expansion-langgraph.py
├─ 06-reflection.py
├─ 06-reflection-langgraph.py
```

Each pair shows the same idea two ways: a lean baseline and a graph-based version.

---

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -U pip
pip install -U langchain langgraph langchain-openai faiss-cpu
export OPENAI_API_KEY=sk-...  # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
```

> Defaults use `gpt-4o-mini`. Swap models inline if you prefer something else.

---

## The six patterns

### 1) Rolling summaries + entity memory

**Purpose:** structure chat into three buffers—recent turns, a short running summary, and an entity ledger (people, orgs, dates, IDs).
**Run:**

```bash
python 01-rolling-summaries.py
python 01-rolling-summaries-langgraph.py
```

### 2) Checkpointed agent graph

**Purpose:** persist `plan / step / result / query` so multi-step flows can resume mid-run.
**Run:**

```bash
python 02-checkpoints.py
python 02-checkpoints-langraph.py
```

### 3) Hot vs. cold memory

**Purpose:** tiny hot window for raw turns; older details spill to a cold store and are recalled on demand.
**Run:**

```bash
python 03-hot-cold.py
python 03-hot-cold-langgraph.py
```

### 4) Adaptive retrieval (gate → draft → critique)

**Purpose:** retrieve only when needed; draft an answer; critique it against sources.
**Run:**

```bash
python 04-adaptive-retrieval.py
python 04-adaptive-retrieval-langgraph.py
```

### 5) HyDE query expansion

**Purpose:** boost recall on skinny queries by generating a short hypothetical answer, embedding it, then retrieving near it.
**Run:**

```bash
python 05-query-expansion.py
python 05-query-expansion-langgraph.py
```

### 6) Reflection buffer (lessons learned)

**Purpose:** after each attempt, store a brief lesson; future attempts read those notes to avoid repeat mistakes.
**Run:**

```bash
python 06-reflection.py
python 06-reflection-langgraph.py
```

---

## Model notes

* If a chat model rejects `stop` parameters, avoid agent wrappers that inject `stop` or use a model that supports it.
* Lower temperature for crisper outputs. Add line caps in prompts (e.g., “≤ 8 lines”) to keep answers short.
* For local/OpenAI-compatible endpoints, point `ChatOpenAI` at your base URL and API key.

---

## Troubleshooting

**LangGraph: `ValueError: 'X' is already being used as a state key`**
Node IDs must not reuse state keys. Use nouns for state (`plan`, `step`, `result`, `query`) and verbs for nodes (`plan_step`, `act_step`, `finalize_step`).

**LangGraph: `Checkpointer requires ... ['thread_id', ...]`**
When compiling with a checkpointer (e.g., `MemorySaver()`), pass a config:

```python
cfg = {"configurable": {"thread_id": "run-1"}}
app.invoke(state, config=cfg)
```

**FAISS on Apple Silicon**
Use `faiss-cpu`. If wheels complain, try Python 3.10–3.12.

---

## Tips for production

* Keep summaries and entity rows in a real store (DB or vector DB) so threads resume cleanly.
* Add a budgeted “swapper” that moves old turns from hot → cold before each model call.
* Retrieve broadly, re-rank with the model, then compress the final pack to keep prompts lean.
* Log `plan / step / result` per run for debuggability.

---

## License

MIT. Use, modify, and ship.
