from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model

# Initialize the LLM
model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)

# Company leave policy
policy = (
    "Leave policy of Orchid Robotics (updated 1 March 2026): "
    "every employee gets 24 paid leave days per year. "
    "Up to 8 unused days carry over to the next year. "
    "Leave of more than 5 days in a row needs approval "
    "from the department head."
)

# User question
question = (
    "How many unused leave days can an Orchid Robotics "
    "employee carry over?"
)

# Ask without context
print("Without context:")
print(model.invoke(question).content)

# Add policy information to the prompt
prompt = (
    "Answer using only this context.\n\n"
    f"Context: {policy}\n\n"
    f"Question: {question}"
)

# Ask with context
print("\nWith context:")
print(model.invoke(prompt).content)