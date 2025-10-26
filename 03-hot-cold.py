from collections import deque

HOT_MAX = 1200  # tokens budget (pretend)
hot_context = deque([], maxlen=12)    # recent turns
cold_store = {}                       # id -> note/long text

def add_turn(u, a):
    hot_context.append(("U", u)); hot_context.append(("A", a))
    if sum(len(x[1]) for x in hot_context) > HOT_MAX:
        # spill to cold store
        key = f"spill_{len(cold_store)+1}"
        cold_store[key] = " ".join([t+":"+m for t,m in list(hot_context)[:6]])
        for _ in range(6): hot_context.popleft()

def recall_cold(query):
    # naive lexical recall; replace with vector store
    best = [k for k,v in cold_store.items() if any(w in v for w in query.split())]
    return [cold_store[k] for k in best[:2]]

def build_prompt(user_input):
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-5-mini")
    cold_hits = recall_cold(user_input)
    history = "\n".join([f"{t}: {m}" for t,m in hot_context])
    prompt = f"Cold notes:\n{cold_hits}\nHistory:\n{history}\nUser:{user_input}\nAnswer:"
    out = llm.invoke(prompt).content
    add_turn(user_input, out)
    return out

print(build_prompt("What did we decide about Priya's meeting?"))
