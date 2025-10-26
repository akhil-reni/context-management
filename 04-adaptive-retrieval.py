# pip install langchain faiss-cpu
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate

emb = OpenAIEmbeddings()
# Build your index once; here we fake it:
docs = ["Acme policy on leave", "Acme address Bangalore", "Client Priya notes"]
store = FAISS.from_texts(docs, emb)
retriever = store.as_retriever(search_kwargs={"k": 4})
llm = ChatOpenAI(model="gpt-5-mini")

def should_retrieve(q: str) -> bool:
    gate = llm.invoke(f"Question: {q}\nIf external knowledge needed, answer 'YES' else 'NO'.").content.strip().upper()
    return "YES" in gate

def self_critique(answer: str, cites: list[str]) -> str:
    prompt = f"Answer:\n{answer}\nSources:\n{cites}\nCheck for errors; revise if needed. Output final answer."
    return llm.invoke(prompt).content

def answer(q: str):
    ctx = []
    if should_retrieve(q):
        ctx = [d.page_content for d in retriever.get_relevant_documents(q)]
    draft = llm.invoke(f"Context:\n{ctx}\nQ:{q}\nA:").content
    final = self_critique(draft, ctx)
    return final

print(answer("Where is Acme's Bangalore office?"))
