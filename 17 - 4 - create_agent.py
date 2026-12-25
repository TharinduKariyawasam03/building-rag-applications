
from dotenv import load_dotenv
load_dotenv()

from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

# The retriever must be created from your previous vector store.
# Example:
# retriever = store.as_retriever(search_kwargs={"k": 2})

# 1. Create the search tool
@tool
def search_papers(query: str) -> str:
    """Search two research papers (the Transformer paper and the QZhou-Embedding report) and return matching passages."""

    docs = retriever.invoke(query)

    return "\n\n".join(
        f"[{d.metadata['source']} p.{d.metadata['page']}] {d.page_content}"
        for d in docs
    )

# 2. Create the agent
agent = create_agent(
    init_chat_model(
        "groq:openai/gpt-oss-120b",
        temperature=0
    ),
    tools=[search_papers],
    system_prompt=(
        "Answer questions about the two papers. "
        "Use search_papers when you need facts from them. "
        "Answer in at most three sentences."
    ),
)

# 3. Ask a question
result = agent.invoke({
    "messages": [
        ("user", "Why is the attention score scaled?")
    ]
})

# 4. Print the final answer
print(result["messages"][-1].content)
