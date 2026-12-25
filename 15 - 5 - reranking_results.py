
from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel
from langchain.chat_models import init_chat_model


# Initialize the LLM
model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)

# Create retriever from the existing vector store
retriever = store.as_retriever(search_kwargs={"k": 3})


# Define structured output schemas
class Rewrites(BaseModel):
    queries: list[str]


class Scores(BaseModel):
    scores: list[int]


# Original question
question = "What did text embeddings evolve from?"


# STEP 1: Generate rewritten queries
rewrites = model.with_structured_output(
    Rewrites,
    method="json_schema"
).invoke(
    "Rewrite this question as 3 short search queries, each worded differently, "
    "as they might appear in a research paper.\nQuestion: " + question
).queries

print("\nRewritten queries:")
print(rewrites)


# STEP 2: Combine results using RRF
def fuse(*result_lists, k=60):
    scores, docs = {}, {}

    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            scores[doc.id] = scores.get(doc.id, 0) + 1 / (k + rank)
            docs[doc.id] = doc

    return [
        docs[i]
        for i in sorted(scores, key=scores.get, reverse=True)
    ]


# Retrieve results for original and rewritten questions
candidates = fuse(
    *[retriever.invoke(q) for q in [question] + rewrites]
)[:5]

print("\nFused candidates:")
print([d.id for d in candidates])


# STEP 3: Prepare passages for the LLM
passages = "\n\n".join(
    f"Passage {i}: {d.page_content}"
    for i, d in enumerate(candidates)
)


# STEP 4: Score candidate passages
graded = model.with_structured_output(
    Scores,
    method="json_schema"
).invoke(
    f"Score each passage from 0 to 10 for how well it answers the question.\n"
    f"Question: {question}\n\n{passages}"
).scores

print("\nRelevance scores:")
print(graded)


# STEP 5: Rerank candidates
reranked = [
    d for _, d in sorted(
        zip(graded, candidates),
        key=lambda pair: -pair[0]
    )
]

print("\nReranked documents:")
print([d.id for d in reranked])


# Display the best chunk
print("\nTop chunk:")
print(repr(reranked[0].page_content[:70]))
