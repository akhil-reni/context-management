# pip install -U langchain langchain-openai

from langchain_openai import ChatOpenAI
from langchain.memory import ConversationSummaryMemory, ConversationEntityMemory
from langchain_core.prompts import PromptTemplate

llm = ChatOpenAI(model="gpt-5-mini")

# Still supported (though deprecated) memories
summary_mem = ConversationSummaryMemory(llm=llm, return_messages=True)
entity_mem = ConversationEntityMemory(llm=llm)

TEMPLATE = """You are a concise assistant.
Entities (key facts): {entities}
Summary so far: {summary}
Recent chat:
{history}

User: {input}
Assistant:"""
prompt = PromptTemplate.from_template(TEMPLATE)
chain = prompt | llm  # LCEL

def run_turn(user_input: str):
    # recent raw lines for context color
    recent = summary_mem.chat_memory.messages[-6:]
    history = "\n".join([m.content for m in recent])

    # pull current entity snapshot the supported way
    ent_vars = entity_mem.load_memory_variables({"input": user_input})
    entities = ent_vars.get("entities", {})

    # generate
    out = chain.invoke({
        "entities": entities,
        "summary": getattr(summary_mem, "buffer", ""),
        "history": history,
        "input": user_input,
    }).content

    # ✅ update both memories in one go
    # This appends the turn and refreshes the running summary internally.
    summary_mem.save_context({"input": user_input}, {"output": out})
    entity_mem.save_context({"input": user_input}, {"output": out})

    return out

if __name__ == "__main__":
    print(run_turn("I'm meeting Priya from Acme on Tuesday."))
    print(run_turn("Set it for 3pm at the Indiranagar office."))
    # peek at entities now
    print("Entities:", entity_mem.load_memory_variables({"input": ""})["entities"])
