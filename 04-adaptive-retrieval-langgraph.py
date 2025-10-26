# pip install -U langgraph langchain langchain-openai faiss-cpu

from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# --- LLM + tiny FAISS index ---
llm = ChatOpenAI(model="gpt-5-mini", temperature=1)
emb = OpenAIEmbeddings()
docs = [
    "Acme policy on leave",
    "Acme address Bangalore: MG Road, Bengaluru 560001",
    "Client Priya notes"
]
store = FAISS.from_texts(docs, emb)
retriever = store.as_retriever(search_kwargs={"k": 4})

# --- State (keys must NOT be used as node ids) ---
class RState(TypedDict):
    q: str
    ctx: List[str]
    draft_text: str
    final_answer: str

# --- Nodes ---
def gate(s: RState):
    decision = llm.invoke(
        f"Question: {s['q']}\nAnswer ONLY YES or NO: do you need external retrieval?"
    ).content.strip().upper()
    ctx = []
    if "YES" in decision:
        ctx = [d.page_content for d in retriever.get_relevant_documents(s["q"])]
    return {"ctx": ctx}

def write_draft(s: RState):
    draft = llm.invoke(
        f"Context:\n{s['ctx']}\n\nQ: {s['q']}\nDraft a concise answer:"
    ).content
    return {"draft_text": draft}

def critique(s: RState):
    final = llm.invoke(
        "Review and revise if needed.\n"
        f"Draft:\n{s['draft_text']}\n\n"
        f"Sources:\n{s['ctx']}\n\n"
        "Return the final answer only."
    ).content
    return {"final_answer": final}

# --- Graph wiring (node ids ≠ state keys) ---
g = StateGraph(RState)
g.add_node("gate", gate)
g.add_node("write_draft", write_draft)
g.add_node("critique", critique)
g.set_entry_point("gate")
g.add_edge("gate", "write_draft")
g.add_edge("write_draft", "critique")
g.add_edge("critique", END)

app = g.compile(checkpointer=MemorySaver())

if __name__ == "__main__":
    cfg = {"configurable": {"thread_id": "r1"}}
    result = app.invoke(
        {"q": "Where is Acme's Bangalore office?", "ctx": [], "draft_text": "", "final_answer": ""},
        config=cfg
    )
    print(result["final_answer"])
