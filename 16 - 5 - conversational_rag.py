
from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

# 1. Initialize the model
model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)

# 2. Connect the existing vector store
retriever = store.as_retriever(
    search_kwargs={"k": 2}
)

# 3. Create the question-condensing prompt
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

# 4. Create the answer prompt
answer = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer in at most three sentences, using only the context. "
        "If the answer is not there, say so.\n\nContext:\n{context}"
    ),
    ("placeholder", "{history}"),
    ("human", "{question}"),
])

# 5. Create conversation history
history = []

# 6. Create the chat function
def chat(question):

    # Rewrite only if history exists
    standalone = (
        (condense | model).invoke({
            "history": history,
            "question": question
        }).content
        if history else question
    )

    # Retrieve relevant documents
    docs = retriever.invoke(standalone)

    # Combine document text
    context = "\n\n".join(
        d.page_content for d in docs
    )

    # Generate final answer
    reply = (answer | model).invoke({
        "context": context,
        "history": history,
        "question": question
    }).content

    # Update history
    history.extend([
        HumanMessage(question),
        AIMessage(reply)
    ])

    return standalone, [d.id for d in docs], reply


# 7. Test three conversation turns
questions = [
    "What is scaled dot-product attention?",
    "Why is that needed?",
    "How does that change with several heads?"
]

for q in questions:

    standalone, ids, reply = chat(q)

    print("\nYOU:", q)
    print("Searched for:", standalone)
    print("Chunks:", ids)
    print("AI:", reply)

    print(
        "Without rewriting:",
        [d.id for d in retriever.invoke(q)]
    )
