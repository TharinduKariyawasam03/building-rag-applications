
from dotenv import load_dotenv
load_dotenv()

# ==========================================================
# 1. IMPORTS
# ==========================================================

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.tools import tool

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore


# ==========================================================
# 2. LOAD BOTH RESEARCH PAPERS
# ==========================================================

print("\nLoading research papers...")

attention_loader = PyPDFLoader("attention.pdf")
qzhou_loader = PyPDFLoader("qzhou.pdf")

attention_docs = attention_loader.load()
qzhou_docs = qzhou_loader.load()

# Combine documents
documents = attention_docs + qzhou_docs

print("Attention paper pages:", len(attention_docs))
print("QZhou paper pages:", len(qzhou_docs))
print("Total pages:", len(documents))


# ==========================================================
# 3. SPLIT DOCUMENTS INTO CHUNKS
# ==========================================================

print("\nSplitting documents...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

# Assign stable chunk IDs
for i, chunk in enumerate(chunks):
    chunk.id = f"c{i}"

print("Total chunks:", len(chunks))


# ==========================================================
# 4. CREATE EMBEDDINGS
# ==========================================================

print("\nCreating embeddings...")

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# ==========================================================
# 5. CREATE VECTOR STORE
# ==========================================================

print("\nCreating vector store...")

store = InMemoryVectorStore.from_documents(
    chunks,
    embeddings
)

print("Vector store created successfully!")


# ==========================================================
# 6. CREATE RETRIEVER
# ==========================================================

retriever = store.as_retriever(
    search_kwargs={"k": 2}
)


# ==========================================================
# 7. CREATE SEARCH TOOL
# ==========================================================

@tool
def search_papers(query: str) -> str:
    """Search two research papers (the Transformer paper and the QZhou-Embedding report) and return matching passages."""

    print(f"\n[TOOL CALLED] Search query: {query}")

    docs = retriever.invoke(query)

    results = "\n\n".join(
        f"[{d.metadata['source']} p.{d.metadata['page']}] "
        f"{d.page_content}"
        for d in docs
    )

    return results


# ==========================================================
# 8. INITIALIZE THE LLM
# ==========================================================

model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)


# ==========================================================
# 9. CREATE THE AGENT
# ==========================================================

agent = create_agent(
    model,
    tools=[search_papers],
    system_prompt=(
        "Answer questions about the two research papers. "
        "Use search_papers when you need facts from them. "
        "Answer in at most three sentences."
    )
)


# ==========================================================
# 10. CREATE FUNCTION TO ASK THE AGENT
# ==========================================================

def ask(question):

    print("\n" + "=" * 60)
    print("USER QUESTION:", question)

    # Run the agent
    result = agent.invoke({
        "messages": [
            ("user", question)
        ]
    })

    # Extract searches selected by the agent
    calls = [
        tc["args"]["query"]
        for m in result["messages"]
        if m.type == "ai"
        for tc in m.tool_calls
    ]

    # Print searches
    print("\nSEARCHES SELECTED BY AGENT:")

    if calls:
        for i, query in enumerate(calls, start=1):
            print(f"{i}. {query}")
    else:
        print("No search was performed.")

    # Print final answer
    print("\nFINAL ANSWER:")
    print(result["messages"][-1].content)

    print("=" * 60)


# ==========================================================
# 11. TEST THREE DIFFERENT QUESTIONS
# ==========================================================

# Question 1: Greeting - ideally no search
ask("Hello! What can you help me with?")

# Question 2: One fact - typically one search
ask("Why is the attention score scaled?")

# Question 3: Two facts - may require multiple searches
ask(
    "Which model is QZhou-Embedding built on, "
    "and how many attention heads does the original Transformer use?"
)
