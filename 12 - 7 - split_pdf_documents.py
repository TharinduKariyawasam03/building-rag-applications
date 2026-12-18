import os
import urllib.request

from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

PAPERS = {
    "attention": "1706.03762",
    "qzhou": "2508.21632",
    "objdet": "1807.05511"
}

pages = []

# Load the PDFs
for name, arxiv_id in PAPERS.items():
    if not os.path.exists(f"{name}.pdf"):
        urllib.request.urlretrieve(
            f"https://arxiv.org/pdf/{arxiv_id}",
            f"{name}.pdf"
        )

    docs = PyPDFLoader(f"{name}.pdf").load()

    for d in docs:
        d.metadata["source_file"] = f"{name}.pdf"

    pages += docs

# Create the text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# Split the PDF pages into chunks
chunks = splitter.split_documents(pages)

print(len(pages), "pages ->", len(chunks), "chunks")

sizes = [len(c.page_content) for c in chunks]

print("shortest", min(sizes))
print("longest", max(sizes))
print("average", sum(sizes) // len(sizes))

print(chunks[5].metadata["source_file"])
print(chunks[5].metadata["page"])

# Compare different settings
for size, overlap in [
    (500, 100),
    (1000, 200),
    (2000, 200),
    (1000, 0)
]:
    n = len(
        RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap
        ).split_documents(pages)
    )

    print(f"chunk_size={size}, chunk_overlap={overlap}: {n} chunks")