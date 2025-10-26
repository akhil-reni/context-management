from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-5-mini")

reflections = []  # tiny buffer of lessons

def solve(task: str):
    attempt = llm.invoke(f"Task:{task}\nConstraints: be concise.\nAnswer:").content
    critique = llm.invoke(f"Attempt:\n{attempt}\nWrite 1-2 bullet 'what to do differently next time'.").content
    reflections.append(critique)
    final = llm.invoke(f"Task:{task}\nRead these notes:\n{reflections[-3:]}\nNow answer again (final).").content
    return final

print(solve("Draft one-line meeting summary."))
