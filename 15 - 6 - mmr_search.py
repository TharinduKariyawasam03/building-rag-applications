from dotenv import load_dotenv
load_dotenv()

# Assume store is already created using your previous RAG setup.

# Normal similarity search
similarity_retriever = store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# MMR search
mmr_retriever = store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 10 # MMR first considers 10 candidate chunks, then selects the final 3.
    }
)

question = "What is attention in Transformers?"

# Retrieve using similarity search
similarity_docs = similarity_retriever.invoke(question)

# Retrieve using MMR
mmr_docs = mmr_retriever.invoke(question)

print("\nSimilarity Search Results:")
for doc in similarity_docs:
    print(doc.page_content[:200])
    print("---")

print("\nMMR Search Results:")
for doc in mmr_docs:
    print(doc.page_content[:200])
    print("---")