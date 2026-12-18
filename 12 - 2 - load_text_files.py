import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import TextLoader, DirectoryLoader

# Create a folder
os.makedirs("text_files", exist_ok=True)

# Create two text files
notes = {
    "python_intro.txt": "Python is a high-level programming language.\nIt is used for web apps, data science and automation.",
    "machine_learning.txt": "Machine learning lets computers learn patterns from data.\nSupervised learning uses labelled examples."
}

for name, text in notes.items():
    with open(f"text_files/{name}", "w", encoding="utf-8") as f:
        f.write(text)

# Load one file
one = TextLoader(
    "text_files/python_intro.txt",
    encoding="utf-8"
).load()

print("Single file:", len(one))
print(one[0].metadata)

# Load all text files
many = DirectoryLoader(
    "text_files", # Folder to read
    glob="**/*.txt", # Select all .txt files, including subfolders
    loader_cls=TextLoader, # Loader used for each file
    loader_kwargs={"encoding": "utf-8"} # Reads text using UTF-8 encoding
).load() # Loads the files

print("Multiple files:", len(many))
print(sorted(d.metadata["source"] for d in many))