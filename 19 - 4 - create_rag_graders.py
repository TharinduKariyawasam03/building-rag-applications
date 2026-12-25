
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain.chat_models import init_chat_model

# 1. Load environment variables
load_dotenv()

# 2. Initialize the judge model
judge = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)

# 3. Define the structured output
class Grade(BaseModel):
    explanation: str
    passed: bool


# 4. Create a reusable grader function
def grader(instruction):

    g = judge.with_structured_output(
        Grade,
        method="json_mode"
    )

    return lambda **kw: g.invoke(
        instruction
        + "\n\n"
        + "\n".join(
            f"{k.upper()}: {v}"
            for k, v in kw.items()
        )
        + "\n\nReturn a JSON object with exactly these fields:"
        + '\n{"explanation": "your reason", "passed": true}'
    ).passed


# 5. Create the four graders

correctness = grader(
    "Compare the ANSWER with the REFERENCE. "
    "Pass if the answer is factually consistent "
    "with the reference; extra detail is fine."
)

relevance = grader(
    "Pass if the ANSWER addresses the QUESTION."
)

groundedness = grader(
    "Pass if every claim in the ANSWER "
    "is supported by the DOCUMENTS."
)

retrieval_relevance = grader(
    "Pass if the DOCUMENTS contain information "
    "that helps answer the QUESTION."
)


# 6. Test the four graders

question = "How many attention heads does the Transformer use?"

reference = "It uses 8 parallel attention heads."

answer = "The Transformer uses 8 attention heads."

documents = """
In this work we employ h = 8 parallel attention
layers, or heads.
"""


# 7. Run evaluations

print("\n========== EVALUATION RESULTS ==========")

print(
    "Correctness:",
    correctness(
        question=question,
        reference=reference,
        answer=answer
    )
)

print(
    "Answer relevance:",
    relevance(
        question=question,
        answer=answer
    )
)

print(
    "Groundedness:",
    groundedness(
        answer=answer,
        documents=documents
    )
)

print(
    "Retrieval relevance:",
    retrieval_relevance(
        question=question,
        documents=documents
    )
)
