# 05-query-expansion-langgraph.py
# pip install -U langgraph langchain langchain-openai faiss-cpu

from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

llm = ChatOpenAI(model="gpt-5-mini", temperature=1)
emb = OpenAIEmbeddings()

# Toy corpus (replace with your docs)
docs = [
    "Tue 3pm meeting with Priya",
    "Room 201",
    "Client Priya notes include prep checklist",
    "Office calendar shows Tuesday meetings start at 3pm",
]
store = FAISS.from_texts(docs, emb)
retriever = store.as_retriever(search_kwargs={"k": 3})


# ---------- State ----------
class HState(TypedDict):
    q: str
    pseudo_text: str
    ctx: List[str]
    answer_text: str


# ---------- Nodes ----------
def make_pseudo(state: HState):
    """HyDE: create a short hypothetical answer to guide retrieval."""
    pseudo = llm.invoke(
        f"Write a concise hypothetical answer (<=2 lines) to:\n{state['q']}"
    ).content
    return {"pseudo_text": pseudo}


def retrieve_ctx(state: HState):
    """Embed the pseudo answer and retrieve nearby docs."""
    vec = emb.embed_query(state["pseudo_text"])
    docs = store.similarity_search_by_vector(vec, k=3)
    return {"ctx": [d.page_content for d in docs]}


def compose_answer(state: HState):
    """Answer using retrieved context."""
    ans = llm.invoke(
        f"Use the context to answer.\n"
        f"Context:\n{state['ctx']}\n\n"
        f"Q: {state['q']}\n"
        f"A (concise):"
    ).content
    return {"answer_text": ans}


# ---------- Graph wiring (node ids ≠ state keys) ----------
graph = StateGraph(HState)
graph.add_node("make_pseudo", make_pseudo)
graph.add_node("retrieve_ctx", retrieve_ctx)
graph.add_node("compose_answer", compose_answer)

graph.set_entry_point("make_pseudo")
graph.add_edge("make_pseudo", "retrieve_ctx")
graph.add_edge("retrieve_ctx", "compose_answer")
graph.add_edge("compose_answer", END)

app = graph.compile(checkpointer=MemorySaver())


# ---------- Run ----------
if __name__ == "__main__":
    # Required when using a checkpointer
    cfg = {"configurable": {"thread_id": "hyde-demo-1"}}

    # Initial empty state + your query
    init_state: HState = {
        "q": "When is the meeting with Priya?",
        "pseudo_text": "",
        "ctx": [],
        "answer_text": "",
    }

    out = app.invoke(init_state, config=cfg)
    print("Pseudo:\n", out["pseudo_text"])
    print("\nContext:\n", out["ctx"])
    print("\nAnswer:\n", out["answer_text"])
