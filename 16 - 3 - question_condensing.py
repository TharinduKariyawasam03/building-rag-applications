
from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

# Initialize the model
model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)

# Previous conversation
history = [
    HumanMessage("What is scaled dot-product attention?"),
    AIMessage("It is an attention function that calculates attention scores.")
]

# Create the condensing prompt
condense = ChatPromptTemplate.from_messages([
    (
        "system",
        "Rewrite the final question as one standalone question "
        "that makes sense without the conversation. "
        "Do not answer it. Return only the rewritten question."
    ),
    ("placeholder", "{history}"),
    ("human", "{question}"),
])

# New follow-up question
question = "What are its advantages?"

# Rewrite the question
standalone = (condense | model).invoke({
    "history": history,
    "question": question
}).content

print("Original question:", question)
print("Standalone question:", standalone)
