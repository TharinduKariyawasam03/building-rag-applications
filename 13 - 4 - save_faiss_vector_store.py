
import os
import urllib.request

from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS


# STEP 1: Download PDF
arxiv_id = "1706.03762"
pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

pdf_path = "attention.pdf"

if not os.path.exists(pdf_path):
    print("Downloading PDF...")
    urllib.request.urlretrieve(pdf_url, pdf_path)

print("PDF ready!")


# STEP 2: Load PDF
loader = PyPDFLoader(pdf_path)
pages = loader.load()

print("Total pages:", len(pages))


# STEP 3: Split PDF into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(pages)

print("Total chunks:", len(chunks))


# STEP 4: Assign stable IDs
for i, c in enumerate(chunks):
    c.id = f"c{i}"

print("Stable IDs assigned!")


# STEP 5: Create embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# STEP 6: Create FAISS vector store
store = FAISS.from_documents(
    chunks,
    embeddings,
    ids=[c.id for c in chunks]
)

print("FAISS vector store created!")


# STEP 7: Save vector store to disk
store.save_local("faiss_demo")

print("Vector store saved successfully!")


# STEP 8: Load saved vector store
again = FAISS.load_local(
    "faiss_demo",
    embeddings,
    allow_dangerous_deserialization=True
)

print("Vector store loaded successfully!")


# STEP 9: Check number of stored vectors
print("Total vectors:", again.index.ntotal)


# STEP 10: Search the loaded vector store
question = "What is scaled dot-product attention?"

results = again.similarity_search_with_score(
    question,
    k=3
)

print("\nSearch question:", question)
print("\nTop matching chunks:")

for doc, score in results:
    print("\nDistance:", round(score, 3))
    print("Chunk ID:", doc.id)
    print("Source:", doc.metadata.get("source"))
    print("Page:", doc.metadata.get("page"))
    print("Text:", doc.page_content[:200])
