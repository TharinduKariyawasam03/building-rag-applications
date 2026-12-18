
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Create embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# Embed one text
vector = embeddings.embed_query(  # embed_query() - Converts one text into a vector.
    "How many days of leave do I get?"
)

print("First 5 numbers:", vector[:5])
print("Number of dimensions:", len(vector))

# Embed multiple texts
vectors = embeddings.embed_documents([ # embed_documents() - Converts multiple texts into vectors.
    "first text",
    "second text"
])

print("Number of texts:", len(vectors))
