from langchain_text_splitters import RecursiveCharacterTextSplitter

text = (
    "RAG splits long documents into chunks. Each chunk is embedded and stored. "
    "At question time the closest chunks are retrieved. They are placed in the prompt. "
    "The model then answers from them."
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=90, # Each chunk is limited to 90 characters.
    chunk_overlap=30 # Up to 30 characters are repeated between neighbouring chunks.
)

chunks = splitter.split_text(text)

for chunk in chunks:
    print(repr(chunk))

# repr() displays the text representation, showing special characters like \n, \t and quotation marks.