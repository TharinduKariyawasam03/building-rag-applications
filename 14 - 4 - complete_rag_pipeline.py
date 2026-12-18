
import os
import urllib.request

from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import InMemoryVectorStore

# 1. Download and load the same four pages used in Lesson 13
PAPERS = {
    "attention": "1706.03762",
    "qzhou": "2508.21632",
}

pages = []

for name, arxiv_id in PAPERS.items():
    path = f"{name}.pdf"

    if not os.path.exists(path):
        url = f"https://arxiv.org/pdf/{arxiv_id}"
        urllib.request.urlretrieve(url, path)

    loader = PyPDFLoader(path)
    pages.extend(loader.load())

# Select the same four pages used in the course
selected_pages = [
    pages[3], pages[4],
    pages[15], pages[16]
]

# 2. Split documents into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(selected_pages)

# 3. Create embeddings and vector store
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

store = InMemoryVectorStore.from_documents( # InMemoryVectorStore uses cosine similarity by default in the LangChain
    chunks,
    embeddings
)

# 4. Create the retriever
retriever = store.as_retriever(
    search_kwargs={"k": 2}
)

# 5. Create the prompt template
model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer the question using only the context. "
               "If the context does not contain the answer, say you do not know. "
               "Cite the source like [file p.N]."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

# 6. Format retrieved documents
def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata['source']} p.{d.metadata['page']}]\n{d.page_content}"
        for d in docs
    )

# 7. Build the complete RAG function
def rag(question):
    docs = retriever.invoke(question)

    reply = (prompt | model).invoke({
        "context": format_docs(docs),
        "question": question
    })

    top = store.similarity_search_with_score(question, k=1)[0][1]

    sources = sorted({
        (d.metadata["source"], d.metadata["page"])
        for d in docs
    })

    return {
        "answer": reply.content,
        "sources": sources,
        "top_score": round(top, 3)
    }

# 8. Ask a question
question = "Why are the dot products divided by the square root of dk?"



answer = rag(question)

print("Question:", question)
print("Answer:", answer)
