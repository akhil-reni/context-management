# pip install -U langgraph langchain langchain-openai

from typing import TypedDict
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI

# ---- LLM ----
# Use a chat model that works cleanly with LangChain (e.g., gpt-4o-mini).
# If you use a model that rejects `stop`, keep it simple (no agents).
llm = ChatOpenAI(model="gpt-5-mini", temperature=1)

# ---- Tiny search tool (replace with your RAG) ----
def search_tool(q: str) -> str:
    db = {
        "acme india hq address": "Acme India HQ — 12 MG Road, Bengaluru 560001.",
        "acme india address": "Main office: MG Road, Bengaluru. Regional: Indiranagar."
    }
    ql = q.lower().strip()
    for k, v in db.items():
        if all(tok in ql for tok in k.split()):
            return v
    return f"(stub) no exact hit for: {q}"

# ----- State -----
class AState(TypedDict):
    plan: str
    step: int
    result: str
    query: str

# ----- Nodes -----
def plan_step(s: AState):
    prompt = f"Draft a terse two-step plan to answer: {s['query']}"
    plan = llm.invoke(prompt).content.strip()
    return {"plan": plan, "step": 1}

def act_step(s: AState):
    # Let the LLM refine the search query, then call the tool
    refine = llm.invoke(
        f"Refine a short web-search query for: {s['query']}\nReturn only the query."
    ).content.strip()
    evidence = search_tool(refine)
    combined = f"SearchQuery: {refine}\nEvidence: {evidence}"
    return {"result": combined, "step": 2}

def final_answer(s: AState):
    prompt = (
        "Use the evidence to answer the user clearly.\n"
        f"Question: {s['query']}\n"
        f"Evidence:\n{s['result']}\n\n"
        "If evidence is weak, say so briefly but still give your best answer. Keep it short."
    )
    answer = llm.invoke(prompt).content.strip()
    return {"result": answer}

# ----- Graph -----
g = StateGraph(AState)
g.add_node("plan_step", plan_step)
g.add_node("act_step", act_step)
g.add_node("final_answer", final_answer)

g.set_entry_point("plan_step")
g.add_edge("plan_step", "act_step")
g.add_edge("act_step", "final_answer")
g.add_edge("final_answer", END)

app = g.compile(checkpointer=MemorySaver())

if __name__ == "__main__":
    cfg = {"configurable": {"thread_id": "run-1"}}
    state = app.invoke({"query": "Find Acme India's HQ address", "step": 0, "plan": "", "result": ""}, config=cfg)
    print("Result:", state["result"])

    state2 = app.invoke({"query": "Acme India address", "step": 0, "plan": "", "result": ""}, config=cfg)
    print("Result 2:", state2["result"])
