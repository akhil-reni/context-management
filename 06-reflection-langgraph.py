from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

# ---- LLM ----
llm = ChatOpenAI(model="gpt-5-mini", temperature=1)  # swap if you prefer another

# ---- State ----
class FState(TypedDict):
    task: str
    attempt: str
    notes: List[str]
    final: str

# ---- Nodes (ids ≠ state keys) ----
def do_attempt(s: FState):
    draft = llm.invoke(f"Task: {s['task']}\nDraft (1–2 lines):").content
    return {"attempt": draft}

def reflect_notes(s: FState):
    note = llm.invoke(
        "Given the attempt below, write up to 2 crisp lessons.\n"
        f"Attempt:\n{s['attempt']}\n"
        "Lessons (bulleted, max 2):"
    ).content
    # keep only the last 3 notes to stay compact
    existing = s.get("notes") or []
    return {"notes": (existing + [note])[-3:]}

def finalize(s: FState):
    final = llm.invoke(
        f"Task: {s['task']}\n"
        f"Notes:\n{s.get('notes', [])}\n"
        "Produce the final result (concise):"
    ).content
    return {"final": final}

# ---- Graph wiring ----
g = StateGraph(FState)
g.add_node("do_attempt", do_attempt)
g.add_node("reflect_notes", reflect_notes)
g.add_node("finalize", finalize)

g.set_entry_point("do_attempt")
g.add_edge("do_attempt", "reflect_notes")
g.add_edge("reflect_notes", "finalize")
g.add_edge("finalize", END)

app = g.compile()

if __name__ == "__main__":
    out = app.invoke({"task": "Create a 12-word headline", "attempt": "", "notes": [], "final": ""})
    print(out["final"])
