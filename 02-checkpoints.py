# pip install -U langchain langchain-openai

from langchain_openai import ChatOpenAI
from langchain.agents import AgentType, initialize_agent, Tool
from langchain.memory import ConversationBufferMemory

def search_tool(q: str) -> str:
    return f"(search results for: {q})"

# ✅ pick a chat-completions model that supports `stop`
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

tools = [Tool(name="search", func=search_tool, description="web search")]
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
    memory=memory,
    verbose=True,
    handle_parsing_errors=True,
)

res = agent.invoke({"input": "Find Acme India's HQ address."})
print(res["output"])
