from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

llm = ChatOpenAI(model="gpt-5-mini")
emb = OpenAIEmbeddings()
store = FAISS.from_texts(["Priya works at Acme", "Meeting notes Tue 3pm"], emb)

def hyde_search(q: str, k=4):
    pseudo = llm.invoke(f"Write a concise hypothetical paragraph answering:\n{q}").content
    return store.similarity_search_by_vector(emb.embed_query(pseudo), k=k)

def answer(q: str):
    ctx = [d.page_content for d in hyde_search(q)]
    return llm.invoke(f"Context:{ctx}\nQ:{q}\nA:").content

print(answer("When is the meeting with Priya?"))
