
from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

# Initialize model
model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)

# Previous conversation
history = [
    HumanMessage("What is scaled dot-product attention?"),
    AIMessage("It calculates attention scores using query and key vectors.")
]

# Example retrieved context
context = """
Scaled dot-product attention calculates attention scores
using query and key vectors.

The scores are divided by the square root of the
dimension of the key vectors. This helps prevent
extremely large values in the softmax calculation.
"""

# Create answer prompt
answer = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer in at most three sentences, using only the context. "
        "If the answer is not there, say so.\n\nContext:\n{context}"
    ),
    ("placeholder", "{history}"),
    ("human", "{question}"),
])

# Original follow-up question
question = "What happens if we remove it?"

# Generate answer
reply = (answer | model).invoke({
    "context": context,
    "history": history,
    "question": question
}).content

print("Question:", question)
print("AI Answer:", reply)
