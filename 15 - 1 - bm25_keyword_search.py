import re
from dotenv import load_dotenv

load_dotenv()

from langchain_community.retrievers import BM25Retriever

keyword = BM25Retriever.from_documents(
    chunks,
    k=3,
    preprocess_func=lambda text: re.findall(r"\w+", text.lower()) # \w+ is the part that prevents punctuation from interfering with keyword matching.
)

docs = keyword.invoke("RepLLaMA")

for doc in docs:
    print(doc.page_content[:300])