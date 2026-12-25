
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model


# ==========================================
# 1. Load environment variables
# ==========================================

load_dotenv()


# ==========================================
# 2. Load PDF documents
# ==========================================

attention_docs = PyPDFLoader("attention.pdf").load()
qzhou_docs = PyPDFLoader("qzhou.pdf").load()

# Select the four pages used in the course example
pages = (
    attention_docs[3:5]
    + qzhou_docs[0:2]
)

print("Total pages loaded:", len(pages))


# ==========================================
# 3. Split documents into chunks
# ==========================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(pages)

print("Total chunks:", len(chunks))


# ==========================================
# 4. Create embeddings
# ==========================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)


# ==========================================
# 5. Create vector store
# ==========================================

store = InMemoryVectorStore.from_documents(
    chunks,
    embeddings
)

print("Vector store created successfully!")


# ==========================================
# 6. Create retriever
# ==========================================

retriever = store.as_retriever(
    search_kwargs={"k": 3}
)


# ==========================================
# 7. Initialize the RAG application model
# ==========================================

app_model = init_chat_model(
    "groq:openai/gpt-oss-20b",
    temperature=0
)

# Evaluation model (LLM judge)
judge = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)

# ==========================================
# 8. Create the RAG prompt
# ==========================================

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer using only the context. "
        "If the answer is not in the context, "
        "say you do not know. One sentence."
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion: {question}"
    )
])


# ==========================================
# 9. Create the RAG function
# ==========================================

def rag_bot(question):

    # Retrieve relevant documents
    docs = retriever.invoke(question)

    # Combine retrieved document text
    context = "\n\n".join(
        d.page_content for d in docs
    )

    # Generate the answer
    answer = (
        prompt | app_model
    ).invoke({
        "context": context,
        "question": question
    }).content

    # Return both answer and documents
    return {
        "answer": answer,
        "documents": docs
    }


# ==========================================
# 10. Test the RAG function
# ==========================================

question = (
    "How many parallel attention heads "
    "does the Transformer use?"
)

result = rag_bot(question)


# ==========================================
# 11. Display the answer
# ==========================================

print("\n========== RAG ANSWER ==========")
print(result["answer"])


# ==========================================
# 12. Display retrieved documents
# ==========================================

print("\n========== RETRIEVED DOCUMENTS ==========")

for i, doc in enumerate(result["documents"], start=1):

    print(f"\nDocument {i}")

    print("Source:", doc.metadata.get("source"))
    print("Page:", doc.metadata.get("page"))

    print("Content:")
    print(doc.page_content)

    print("-" * 60)
