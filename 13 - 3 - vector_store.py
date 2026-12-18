
from dotenv import load_dotenv
load_dotenv()

import os
import urllib.request

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore


# STEP 1: Download PDF if it doesn't exist
pdf_url = "https://arxiv.org/pdf/1706.03762"
pdf_path = "attention.pdf"

if not os.path.exists(pdf_path):
    urllib.request.urlretrieve(pdf_url, pdf_path)

print("PDF ready!")


# STEP 2: Load PDF
loader = PyPDFLoader(pdf_path)
pages = loader.load()

print("Total pages:", len(pages))


# STEP 3: Split pages into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(pages)

# Give each chunk a stable ID
for i, chunk in enumerate(chunks):
    chunk.id = f"c{i}"

print("Total chunks:", len(chunks))


# STEP 4: Create embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# STEP 5: Create vector store
store = InMemoryVectorStore.from_documents(
    chunks,
    embeddings
)

print("Vector store created!")


# STEP 6: Search for similar chunks
question = "What is scaled dot-product attention?"

results = store.similarity_search_with_score(
    question,
    k=3
)


# STEP 7: Display results
print("\nSearch question:", question)
print("\nTop matching chunks:")

for doc, score in results:
    print("\nScore:", round(score, 3))
    print("Chunk ID:", doc.id)
    print("Source:", doc.metadata["source"])
    print("Page:", doc.metadata["page"])
    print("Text:", doc.page_content[:200])
