
import os
import time
from dotenv import load_dotenv
from pageindex import PageIndexClient

load_dotenv()

# 1. Connect to PageIndex
client = PageIndexClient(
    api_key=os.getenv("PAGEINDEX_API_KEY")
)

# 2. Submit the PDF
result = client.submit_document("attention.pdf")
doc_id = result["doc_id"]

print("Document submitted:", doc_id)

# 3. Wait until the tree is ready
while True:
    status = client.get_document(doc_id)["status"]
    print("Current status:", status)

    if status == "completed":
        break

    time.sleep(5)

# 4. Retrieve the generated tree
tree = client.get_tree(
    doc_id,
    node_summary=True
)["result"]

# 5. Display the tree
print("\nGenerated PageIndex tree:")
print(tree)

# 6. Count the tree nodes
def count_nodes(nodes):
    total = 0

    for node in nodes:
        total += 1

        children = node.get("nodes", [])
        if children:
            total += count_nodes(children)

    return total

print("\nTree node count:", count_nodes(tree))
