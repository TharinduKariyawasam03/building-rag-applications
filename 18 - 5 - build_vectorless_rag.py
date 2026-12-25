
import os
import re
import json
import urllib.request

from dotenv import load_dotenv
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader
from langchain.chat_models import init_chat_model


# 1. Load environment variables
load_dotenv()

# 2. Download the PDF if it does not exist
if not os.path.exists("attention.pdf"):
    urllib.request.urlretrieve(
        "https://arxiv.org/pdf/1706.03762",
        "attention.pdf"
    )

# 3. Load PDF pages
pages = [
    doc.page_content
    for doc in PyPDFLoader("attention.pdf").load()
]

print("Total pages:", len(pages))


# 4. Define the tree structure
class Section(BaseModel):
    node_id: str
    title: str
    start_page: int
    end_page: int
    summary: str


class Tree(BaseModel):
    sections: list[Section]


# 5. Define the section selection structure
class Pick(BaseModel):
    thinking: str
    node_ids: list[str]


# 6. Initialize the LLM
model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0
)


# 7. Create a digest of the PDF pages
def digest_line(i, text):
    headings = re.findall(
        r"^\d+(?:\.\d+)* [A-Z][^\n]{3,70}$",
        text,
        flags=re.M
    )

    return (
        f"[page {i + 1}] "
        f"starts: {text[:150]!r} "
        f"headings: {headings}"
    )


digest = "\n".join(
    digest_line(i, page)
    for i, page in enumerate(pages)
)


# 8. Ask the LLM to build the tree index
tree = model.with_structured_output(
    Tree,
    method="json_schema"
).invoke(
    "Below is the opening text and the numbered headings "
    "found on each page of a paper. Build a table of contents "
    "of 8 to 12 sections. Each section starts on the page "
    "where its heading appears and ends on the page where "
    "the next section starts; use the heading numbers in "
    "the titles. Give each a one-sentence summary and ids "
    "0001, 0002, ...\n\n"
    + digest
).model_dump()


# 9. Display the generated tree
print("\n========== GENERATED TREE ==========")

for section in tree["sections"]:
    print(
        section["node_id"],
        f"p.{section['start_page']}-{section['end_page']}",
        section["title"],
        "|",
        section["summary"]
    )


# 10. Ask a question about the paper
question = (
    "Why does the Transformer divide the dot products "
    "by the square root of the key dimension?"
)


# 11. Ask the LLM to select relevant sections
pick = model.with_structured_output(
    Pick,
    method="json_schema"
).invoke(
    "Question: "
    + question
    + "\nTable of contents:\n"
    + json.dumps(tree["sections"])
    + "\nWhich sections most likely contain the answer? "
      "Return their ids."
)


print("\n========== SELECTED SECTIONS ==========")
print(pick)


# 12. Fetch the full text of selected sections
chosen = [
    section
    for section in tree["sections"]
    if section["node_id"] in pick.node_ids
]

selected_text = "\n".join(
    f"[page {page_number}]\n{pages[page_number - 1]}"
    for section in chosen
    for page_number in range(
        section["start_page"],
        section["end_page"] + 1
    )
)


# 13. Display selected pages
selected_pages = sorted({
    page_number
    for section in chosen
    for page_number in range(
        section["start_page"],
        section["end_page"] + 1
    )
})

print("\nPages read:", selected_pages)
print("Characters retrieved:", len(selected_text))


# 14. Generate the final answer
reply = model.invoke(
    "Answer the question using only the pages below. "
    "Cite page numbers like (p.N). Max three sentences."
    "\n\nQuestion: "
    + question
    + "\n\n"
    + selected_text
)

print("\n========== FINAL ANSWER ==========")
print(reply.content)
