# pip install -U langgraph langchain langchain-openai

from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI

# ----- State -----
class State(TypedDict):
    turns: List[str]
    summary: str
    entities: Dict[str, Any]
    user_input: str
    output: str

llm = ChatOpenAI(model="gpt-5-mini")  # swap to your deployed model
memory = MemorySaver()
workflow = StateGraph(State)

# ----- Nodes -----
def summarize_node(state: State):
    text = "\n".join(state.get("turns", [])[-6:])
    prompt = f"Summarize key facts from the dialogue:\n{text}\n---\nWrite a short, factual summary:"
    summ = llm.invoke(prompt).content
    return {"summary": summ}

def extract_entities_node(state: State):
    ui = state["user_input"]
    prompt = (
        "Extract key entities in JSON with keys: people, orgs, dates, places, ids.\n"
        f"Text: {ui}\nJSON:"
    )
    ents_json = llm.invoke(prompt).content
    # store raw JSON string; you can json.loads() if you want structured data
    merged = dict(state.get("entities", {}))
    merged["last_extract"] = ents_json
    return {"entities": merged}

def respond_node(state: State):
    prompt = (
        f"Entities: {state.get('entities')}\n"
        f"Summary: {state.get('summary')}\n"
        f"User: {state['user_input']}\n"
        "Answer concisely:"
    )
    out = llm.invoke(prompt).content
    new_turns = (state.get("turns") or []) + [f"U:{state['user_input']}", f"A:{out}"]
    return {"output": out, "turns": new_turns}

# ----- Graph wiring -----
workflow.add_node("summarize", summarize_node)
workflow.add_node("extract_entities", extract_entities_node)  # renamed
workflow.add_node("respond", respond_node)

workflow.set_entry_point("summarize")
workflow.add_edge("summarize", "extract_entities")
workflow.add_edge("extract_entities", "respond")
workflow.add_edge("respond", END)

app = workflow.compile(checkpointer=memory)

# ----- Run -----
if __name__ == "__main__":
    state = app.invoke(
        {"turns": [], "summary": "", "entities": {}, "user_input": "Meet Priya from Acme on Tuesday."},
        config={"configurable": {"thread_id": "t1"}}
    )
    print(state["output"])
