
from dotenv import load_dotenv
load_dotenv()

from langchain_core.tools import tool

# Your previous lesson must create or load this retriever.
# For this practice, retriever should already exist.

@tool
def search_papers(query: str) -> str:
    """Search two research papers (the Transformer paper and the QZhou-Embedding report) and return matching passages."""

    # Search the vector store
    docs = retriever.invoke(query)

    # Format the retrieved passages
    return "\n\n".join(
        f"[{d.metadata['source']} p.{d.metadata['page']}] {d.page_content}"
        for d in docs
    )

# Test the Python function through the tool interface
result = search_papers.invoke({
    "query": "Why is the attention score scaled?"
})

print(result)
