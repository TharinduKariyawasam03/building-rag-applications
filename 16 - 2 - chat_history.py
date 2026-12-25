
from langchain_core.messages import HumanMessage, AIMessage

# Create an empty history
history = []

# Add the first conversation
history.extend([
    HumanMessage("What is scaled dot-product attention?"),
    AIMessage("It is an attention function that calculates attention scores.")
])

# Print the history
print("Chat History:")
for message in history:
    print(type(message).__name__, ":", message.content)

# Add another conversation
history.extend([
    HumanMessage("Why is that needed?"),
    AIMessage("Scaling helps prevent extremely large attention scores.")
])

print("\nUpdated History:")

for message in history:
    print(type(message).__name__, ":", message.content)

# Add another conversation
history.extend([
    HumanMessage("What happens if we remove scaling?"),
    AIMessage("Dot products become too large, pushing the softmax into saturated regions with near-zero gradients (vanishing gradients). Training stalls or slows down dramatically.")
])


print("\nTotal messages:", len(history))
