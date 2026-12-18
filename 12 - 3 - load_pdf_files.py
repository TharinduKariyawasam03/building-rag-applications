import os
import urllib.request

from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader

# Three research papers
PAPERS = {
    "attention": "1706.03762",
    "qzhou": "2508.21632",
    "objdet": "1807.05511"
}

pages = []

# Download and load PDFs
for name, arxiv_id in PAPERS.items():

    if not os.path.exists(f"{name}.pdf"):
        urllib.request.urlretrieve(
            f"https://arxiv.org/pdf/{arxiv_id}",
            f"{name}.pdf"
        )

    docs = PyPDFLoader(f"{name}.pdf").load()

    # Add our own metadata
    for d in docs:
        d.metadata["source_file"] = f"{name}.pdf"

    pages += docs

# Display results
for name in PAPERS:
    count = sum(
        d.metadata["source_file"] == f"{name}.pdf"
        for d in pages
    )
    print(name, count, "pages")

print("total documents:", len(pages))

print(sorted(pages[0].metadata))

print(
    pages[0].metadata["source_file"],
    pages[0].metadata["page"],
    pages[0].metadata["total_pages"]
)