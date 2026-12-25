
import os
from dotenv import load_dotenv

from pydantic import BaseModel, Field

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY is missing from .env")

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY is missing from .env")


# --------------------------------------------------
# 2. Load documents
# --------------------------------------------------

attention_docs = PyPDFLoader("attention.pdf").load()
qzhou_docs = PyPDFLoader("qzhou.pdf").load()

documents = (
    attention_docs[3:5] +
    qzhou_docs[0:2]
)

print("Pages loaded:", len(documents))


# --------------------------------------------------
# 3. Split documents into chunks
# --------------------------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

print("Total chunks:", len(chunks))


# --------------------------------------------------
# 4. Create embeddings and vector store
# --------------------------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

store = InMemoryVectorStore.from_documents(
    chunks,
    embeddings
)

retriever = store.as_retriever(
    search_kwargs={"k": 3}
)

print("Vector store created successfully.")


# --------------------------------------------------
# 5. Configure application and judge models
# --------------------------------------------------

app_model = init_chat_model(
    "groq:openai/gpt-oss-20b",
    temperature=0
)

judge = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)


# --------------------------------------------------
# 6. Create RAG prompt
# --------------------------------------------------

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer using only the provided context. "
        "If the answer is not in the context, say you don't know. "
        "Answer in one sentence."
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion: {question}"
    )
])


# --------------------------------------------------
# 7. Create RAG function
# --------------------------------------------------

def rag_bot(question):

    docs = retriever.invoke(question)

    context = "\n\n".join(
        d.page_content for d in docs
    )

    answer = (
        prompt | app_model
    ).invoke({
        "context": context,
        "question": question
    }).content

    return {
        "answer": answer,
        "documents": docs
    }


# --------------------------------------------------
# 8. Create test dataset
# --------------------------------------------------

dataset = [
    {
        "question": "Which foundation model is QZhou-Embedding built upon?",
        "reference": "It is built upon Qwen2.5-7B-Instruct.",
        "needle": "Qwen2.5-7B-Instruct"
    },
    {
        "question": "How many parallel attention heads does the Transformer use?",
        "reference": "It uses h = 8 parallel attention layers, or heads.",
        "needle": "h = 8"
    },
    {
        "question": "What is the inner-layer dimensionality of the feed-forward network?",
        "reference": "The inner layer has dimensionality d_ff = 2048.",
        "needle": "2048"
    },
    {
        "question": "What BLEU score did the Transformer reach on English-to-German translation?",
        "reference": "28.4 BLEU on the WMT 2014 English-to-German task.",
        "needle": "28.4"
    }
]


# --------------------------------------------------
# 9. Create structured output schema for graders
# --------------------------------------------------

class Grade(BaseModel):

    explanation: str = Field(
        description="Explain why the answer passes or fails."
    )

    passed: bool = Field(
        description="Whether the evaluation criterion passes."
    )


# --------------------------------------------------
# 10. Create reusable grader function
# --------------------------------------------------

def grader(instruction):

    g = judge.with_structured_output(
        Grade,
        method="json_mode"
    )

    def evaluate(**kw):

        evaluation_input = (
            instruction
            + "\n\n"
            + "\n".join(
                f"{k.upper()}: {v}"
                for k, v in kw.items()
            )
            + '\n\nReturn a JSON object with exactly these fields: '
            + '{"explanation": "your reason", "passed": true}'
        )

        result = g.invoke(evaluation_input)

        return result.passed

    return evaluate


# --------------------------------------------------
# 11. Create four graders
# --------------------------------------------------

correctness = grader(
    "Compare the ANSWER with the REFERENCE. "
    "Pass if the answer is factually consistent with "
    "the reference; extra detail is fine."
)

relevance = grader(
    "Pass if the ANSWER addresses the QUESTION."
)

groundedness = grader(
    "Pass if every claim in the ANSWER is supported "
    "by the DOCUMENTS."
)

retrieval_relevance = grader(
    "Pass if the DOCUMENTS contain information that "
    "helps answer the QUESTION."
)


# --------------------------------------------------
# 12. Run evaluation
# --------------------------------------------------

rows = []

for ex in dataset:

    print("\nEvaluating:", ex["question"])

    # Run RAG
    out = rag_bot(ex["question"])

    answer = out["answer"]

    # Combine retrieved document content
    docs_text = "\n\n".join(
        d.page_content for d in out["documents"]
    )

    # Four graders
    correctness_result = correctness(
        ANSWER=answer,
        REFERENCE=ex["reference"]
    )

    relevance_result = relevance(
        ANSWER=answer,
        QUESTION=ex["question"]
    )

    groundedness_result = groundedness(
        ANSWER=answer,
        DOCUMENTS=docs_text
    )

    retrieval_result = retrieval_relevance(
        DOCUMENTS=docs_text,
        QUESTION=ex["question"]
    )

    # Find expected text position
    hit_rank = next(
        (
            i for i, d in enumerate(out["documents"], 1)
            if ex["needle"] in d.page_content
        ),
        None
    )

    # Save results
    rows.append({
        "question": ex["question"][:38],
        "answer": answer,
        "correctness": correctness_result,
        "relevance": relevance_result,
        "groundedness": groundedness_result,
        "retrieval_ok": retrieval_result,
        "hit_rank": hit_rank
    })


# --------------------------------------------------
# 13. Display individual results
# --------------------------------------------------

print("\n\n========== INDIVIDUAL RESULTS ==========")

for row in rows:

    print("\nQuestion:", row["question"])
    print("Answer:", row["answer"])
    print("Correctness:", row["correctness"])
    print("Relevance:", row["relevance"])
    print("Groundedness:", row["groundedness"])
    print("Retrieval:", row["retrieval_ok"])
    print("Hit rank:", row["hit_rank"])


# --------------------------------------------------
# 14. Calculate evaluation totals
# --------------------------------------------------

total = len(rows)

print("\n\n========== EVALUATION SUMMARY ==========")

print(
    "Correctness:",
    sum(r["correctness"] for r in rows),
    "/",
    total
)

print(
    "Relevance:",
    sum(r["relevance"] for r in rows),
    "/",
    total
)

print(
    "Groundedness:",
    sum(r["groundedness"] for r in rows),
    "/",
    total
)

print(
    "Retrieval relevance:",
    sum(r["retrieval_ok"] for r in rows),
    "/",
    total
)


# --------------------------------------------------
# 15. Calculate Hit Rate @3
# --------------------------------------------------

hit_rate = sum(
    r["hit_rank"] is not None for r in rows
) / total

print("\nHit Rate @3:", round(hit_rate, 2))


# --------------------------------------------------
# 16. Calculate Mean Reciprocal Rank (MRR)
# --------------------------------------------------

mrr = sum(
    1 / r["hit_rank"]
    for r in rows
    if r["hit_rank"] is not None
) / total

print("MRR:", round(mrr, 2))
