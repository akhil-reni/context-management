from langgraph.graph import StateGraph, END
from typing import List
from typing import TypedDict

class MState(TypedDict):
    hot: List[str]
    cold: List[str]
    user_input: str
    output: str

def swapper(s: MState):
    hot = (s.get("hot") or [])[-10:]
    cold = (s.get("cold") or [])
    if sum(len(x) for x in hot) > 1500 and len(hot) > 6:
        cold.append(" | ".join(hot[:4])); hot = hot[4:]
    return {"hot": hot, "cold": cold}

def answer(s: MState):
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-5-mini")
    ctx = "\n".join((s.get("cold") or [])[-2:] + (s.get("hot") or [])[-6:])
    out = llm.invoke(f"Notes:\n{ctx}\nUser:{s['user_input']}\nAnswer:").content
    return {"output": out, "hot": (s.get("hot") or []) + [f"U:{s['user_input']}", f"A:{out}"]}

g = StateGraph(MState)
g.add_node("swap", swapper)
g.add_node("answer", answer)
g.set_entry_point("swap")
g.add_edge("swap", "answer")
g.add_edge("answer", END)
app = g.compile()
print(app.invoke({"hot": [], "cold": [], "user_input": "Status on Tuesday meeting?"})["output"])
