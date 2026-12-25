# Building RAG Applications

A practical learning repository covering **Retrieval-Augmented
Generation (RAG)** with Python, LangChain, vector databases, embeddings,
conversational retrieval, agentic retrieval, evaluation, and
document-chat applications.

This repository documents my hands-on learning journey through the RAG
section of a Generative AI and Agentic AI course. It includes
explanations, experiments, Python implementations, and practical
examples.

> **Learning focus:** Understand how a RAG system loads knowledge,
> retrieves relevant information, gives that information to an LLM, and
> produces answers grounded in source documents.

------------------------------------------------------------------------

## Table of Contents

-   [What is RAG?](#what-is-rag)
-   [Why RAG?](#why-rag)
-   [How RAG Works](#how-rag-works)
-   [RAG Architecture](#rag-architecture)
-   [Technologies](#technologies)
-   [Lessons Covered](#lessons-covered)
-   [Core RAG Concepts](#core-rag-concepts)
-   [Retrieval Methods](#retrieval-methods)
-   [Conversational and Agentic RAG](#conversational-and-agentic-rag)
-   [RAG Evaluation](#rag-evaluation)
-   [Project Structure](#project-structure)
-   [Environment Setup](#environment-setup)
-   [Environment Variables](#environment-variables)
-   [Run Python Files](#run-python-files)
-   [Important Notes](#important-notes)
-   [Learning Outcomes](#learning-outcomes)
-   [Resources](#resources)

------------------------------------------------------------------------

## What is RAG?

**Retrieval-Augmented Generation (RAG)** is a technique that improves
the responses of a Large Language Model (LLM) by retrieving relevant
information from an external knowledge source and providing it to the
model as context.

Instead of relying only on information learned during training, the LLM
receives relevant document content at question time.

### Simple example

Imagine a company has an internal HR policy document.

A user asks:

> How many annual leave days do employees receive?

A RAG application:

1.  Searches the HR policy documents.
2.  Retrieves the relevant paragraph.
3.  Sends the paragraph and question to the LLM.
4.  Generates an answer using the retrieved information.

The LLM does not need to be retrained whenever the HR policy changes.
The document index can be updated instead.

------------------------------------------------------------------------

## Why RAG?

LLMs have limitations:

-   Their training knowledge may be outdated.
-   They may not know private company information.
-   They may generate incorrect information (hallucinations).
-   They may not have access to an organisation's internal documents.

RAG helps address these limitations by connecting an LLM to an external
knowledge source.

### RAG vs Fine-tuning vs Prompting

  ------------------------------------------------------------------------
  Approach              Main purpose                Changes model weights?
  --------------------- --------------------- ----------------------------
  Prompting             Guide the model using                           No
                        instructions and
                        supplied context

  RAG                   Retrieve external                               No
                        information and
                        provide it to the
                        model

  Fine-tuning           Adapt model behaviour                          Yes
                        using additional
                        training
  ------------------------------------------------------------------------

RAG is especially useful when information changes frequently or comes
from private documents.

**Important:** RAG can reduce hallucinations when relevant source
information is retrieved and used correctly. It does not guarantee that
every answer will be correct.

------------------------------------------------------------------------

## How RAG Works

A typical RAG system has two main stages:

### 1. Indexing stage

The indexing stage prepares documents so that they can be searched.

1.  **Load documents** -- read PDFs, text files, web pages, or other
    supported sources.
2.  **Split documents** -- divide long documents into smaller chunks.
3.  **Generate embeddings** -- convert each chunk into a numerical
    vector representing its meaning.
4.  **Store vectors** -- save vectors and associated document
    information in a vector store.

### 2. Question-answering stage

When a user asks a question:

1.  Convert the question into an embedding using the same embedding
    model.
2.  Search the vector store for similar chunks.
3.  Retrieve the most relevant chunks.
4.  Add the retrieved text and question to the prompt.
5.  Send the prompt to the LLM.
6.  Return the generated answer, optionally with source references.

### RAG workflow

``` text
                 INDEXING
Documents
    |
    v
Load Documents
    |
    v
Split into Chunks
    |
    v
Generate Embeddings
    |
    v
Store in Vector Database
    |
    v
Searchable Knowledge Index


             QUESTION ANSWERING
User Question
    |
    v
Embed Question
    |
    v
Retrieve Relevant Chunks
    |
    v
Build Prompt (Question + Context)
    |
    v
LLM
    |
    v
Answer (+ Sources)
```

------------------------------------------------------------------------

## RAG Architecture

### Main components

  Component           Responsibility
  ------------------- ----------------------------------------------
  Document loader     Reads source documents
  Text splitter       Divides documents into chunks
  Embedding model     Converts text into vectors
  Vector store        Stores and searches vectors
  Retriever           Finds relevant document chunks
  Prompt template     Combines instructions, context, and question
  LLM                 Generates the final response
  Evaluation system   Measures retrieval and answer quality

### Document objects

LangChain commonly represents loaded content using a `Document` object.

A document contains:

-   `page_content` -- the actual text.
-   `metadata` -- information such as source filename and page number.

Example:

``` python
Document(
    page_content="The Transformer uses attention mechanisms.",
    metadata={"source": "attention.pdf", "page": 2}
)
```

Metadata helps identify where retrieved information came from.

------------------------------------------------------------------------

## Technologies

The practical work in this repository uses the following tools.

  Technology                 Usage
  -------------------------- ----------------------------------------------------------
  Python                     Main programming language
  LangChain                  Connects models, prompts, loaders, retrievers, and tools
  LangChain Core             Core message, prompt, and runnable abstractions
  LangChain Community        Document loaders and integrations
  LangChain Text Splitters   Splits documents into chunks
  Groq                       Hosts chat models used for generation and evaluation
  GPT-OSS-120B               Chat and judge model in course examples
  GPT-OSS-20B                Application model in the RAG evaluation example
  Google Gemini Embeddings   Generates text embeddings
  FAISS                      Vector similarity search and local vector index
  Pydantic                   Defines and validates structured output
  PyPDF                      Supports PDF loading
  python-dotenv              Loads API keys from `.env`

------------------------------------------------------------------------

## Lessons Covered

The RAG learning section covers the following topics.

  ------------------------------------------------------------------------
                        Lesson Topic                 Main learning
  ---------------------------- --------------------- ---------------------
                            11 Retrieval-Augmented   RAG fundamentals,
                               Generation            indexing, retrieval,
                                                     augmentation,
                                                     generation

                            12 Loading and Chunking  Document loaders,
                               Documents             `Document`, chunk
                                                     size, overlap,
                                                     metadata

                            13 Embeddings and Vector Embeddings,
                               Stores                similarity, vector
                                                     stores, FAISS

                            14 Building a RAG        Retriever, prompt,
                               Pipeline              LLM, complete RAG
                                                     chain

                            15 Better Retrieval      BM25, hybrid search,
                                                     RRF, metadata
                                                     filters, query
                                                     rewriting, reranking,
                                                     MMR

                            16 Conversational RAG    Chat history,
                                                     question
                                                     condensation,
                                                     follow-up questions

                            17 Agentic RAG           LLM decides when and
                                                     how to retrieve
                                                     information

                            18 Vectorless RAG        Tree-based document
                                                     indexing and
                                                     retrieval without
                                                     vector embeddings

                            19 Evaluating RAG        Correctness,
                                                     groundedness,
                                                     relevance, Hit Rate,
                                                     MRR


  ------------------------------------------------------------------------

------------------------------------------------------------------------

## Core RAG Concepts

### 1. Document loading

Document loaders read content from different sources.

Examples:

``` python
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader
)

loader = PyPDFLoader("document.pdf")
documents = loader.load()
```

Common loaders:

-   `PyPDFLoader` -- PDF documents.
-   `TextLoader` -- text files.
-   `DirectoryLoader` -- files inside a directory.

A PDF loader may create one `Document` per page, with page metadata.

### 2. Chunking

Long documents are split into smaller text sections called chunks.

Why chunk?

-   Embedding models have input limits.
-   Retrieving a whole document may return too much irrelevant
    information.
-   Smaller chunks can provide more focused context.

Example:

``` python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)
```

Important settings:

-   `chunk_size` -- maximum target chunk length.
-   `chunk_overlap` -- repeated text shared between neighbouring chunks.

Overlap helps preserve context across chunk boundaries.

### 3. Embeddings

An embedding is a numerical vector representing text.

Texts with similar meanings can have vectors that are close in the
embedding space.

Example:

``` python
from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)
```

The same embedding model should be used consistently for document chunks
and query embeddings in a vector-search setup.

### 4. Vector stores

A vector store stores embeddings and associated document information,
then supports similarity search.

Example using an in-memory vector store:

``` python
from langchain_core.vectorstores import InMemoryVectorStore

store = InMemoryVectorStore.from_documents(
    chunks,
    embeddings
)

results = store.similarity_search(
    "What is scaled dot-product attention?",
    k=3
)
```

### 5. FAISS

FAISS is a library for efficient similarity search over vectors.

Example:

``` python
from langchain_community.vectorstores import FAISS

store = FAISS.from_documents(
    chunks,
    embeddings
)

store.save_local("faiss_index")
```

Load a saved index:

``` python
store = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)
```

**Security note:** FAISS persistence through LangChain may use
pickle-based metadata. Only load index folders that you created or
otherwise trust. Do not load untrusted pickle files.

### 6. Retrievers

A retriever searches for relevant documents and returns them.

``` python
retriever = store.as_retriever(
    search_kwargs={"k": 3}
)

docs = retriever.invoke("What is attention?")
```

`k=3` requests the top three retrieved chunks.

The retriever is the search interface used by the RAG application.

### 7. RAG prompt and generation

The retrieved chunks are inserted into a prompt with the user's
question.

``` python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer using only the provided context. "
        "If the answer is not in the context, say you do not know."
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion: {question}"
    )
])
```

A simple RAG function:

``` python
def rag_bot(question):
    docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    answer = (prompt | model).invoke({
        "context": context,
        "question": question
    })

    return {
        "answer": answer.content,
        "documents": docs
    }
```

Returning both the answer and documents is useful for source display and
evaluation.

------------------------------------------------------------------------

## Retrieval Methods

Basic vector similarity search is not the only retrieval approach.
Better retrieval techniques can improve the relevance of the context
supplied to the LLM.

### 1. Semantic search

Uses embeddings to find text with similar meaning, even when exact words
differ.

### 2. Keyword search -- BM25

BM25 ranks documents using keyword matching and term statistics.

It can be useful when exact terms, names, identifiers, or technical
words matter.

### 3. Hybrid search

Combines semantic/vector search and keyword search.

This can provide the benefits of both meaning-based and exact-term
retrieval.

### 4. Reciprocal Rank Fusion (RRF)

RRF combines ranked results from multiple retrievers.

A common formula is:

\[ RRF(d)=`\sum`{=tex}\_r `\frac{1}{k+rank_r(d)}`{=tex} \]

Here, `rank_r(d)` is the rank of document `d` in retriever `r`, and `k`
is a smoothing constant.

### 5. Metadata filtering

Restricts retrieval using document metadata.

Examples:

-   Search only a particular PDF.
-   Search only a specific year.
-   Search only documents belonging to a department.

### 6. Query rewriting

Rewrites a user's question to improve retrieval.

Example:

Original:

> Why is it divided by that square root?

Rewritten:

> Why is the dot product divided by the square root of the key dimension
> in scaled dot-product attention?

### 7. Reranking

A reranker evaluates an initial set of retrieved candidates and reorders
them by relevance.

Typical process:

1.  Retrieve a larger candidate set.
2.  Score candidates against the question.
3.  Select the highest-ranked chunks.
4.  Send those chunks to the LLM.

### 8. Maximum Marginal Relevance (MMR)

MMR balances relevance with diversity. It aims to retrieve useful chunks
without returning many nearly identical passages.

------------------------------------------------------------------------

## Conversational and Agentic RAG

### Conversational RAG

Conversational RAG uses chat history to understand follow-up questions.

A common workflow:

``` text
User Question + Chat History
            |
            v
Question Condensation
            |
            v
Standalone Question
            |
            v
Retriever
            |
            v
Relevant Chunks
            |
            v
LLM Answer
            |
            v
Update Chat History
```

Example:

-   User: "What is scaled dot-product attention?"
-   User: "Why is it divided by that square root?"

The second question is rewritten using the previous conversation so that
retrieval can understand it.

Chat history can be stored in a list of messages, trimmed, summarized,
or managed using a checkpointer.

### Agentic RAG

In traditional RAG, the retrieval workflow is mostly predefined.

In Agentic RAG, an LLM-based agent can decide:

-   Whether retrieval is needed.
-   What query to search.
-   Which retrieval tool to use.
-   Whether another search is needed.
-   Whether enough information has been collected.

A retriever can be exposed as a tool for an agent.

**Key difference:**

  Traditional RAG                          Agentic RAG
  ---------------------------------------- ---------------------------------
  Predetermined retrieval flow             Agent decides retrieval actions
  Usually retrieves through a fixed step   May search more than once
  Simpler and predictable                  More flexible, but more complex

### Vectorless RAG

Vectorless RAG retrieves information without relying on embedding-based
vector similarity.

One approach builds a structured tree index:

1.  Read and understand document structure.
2.  Create section titles and summaries.
3.  Organise sections into a tree.
4.  Select relevant nodes for a question.
5.  Retrieve the corresponding source pages.
6.  Generate an answer with source references.

A hybrid design can use vector search to find a document and tree
navigation to locate relevant sections within it.

------------------------------------------------------------------------

## RAG Evaluation

Evaluation checks whether the retriever and answer-generation stages are
working correctly.

A RAG test dataset can contain:

-   `question` -- the question sent to the application.
-   `reference` -- the expected answer.
-   `needle` -- a short text expected in the relevant retrieved chunk.

### Four evaluation metrics

  -----------------------------------------------------------------------
  Metric                  Compares                Purpose
  ----------------------- ----------------------- -----------------------
  Correctness             Answer vs reference     Checks factual
                                                  consistency

  Groundedness            Answer vs retrieved     Checks whether claims
                          documents               are supported

  Answer relevance        Answer vs question      Checks whether the
                                                  answer addresses the
                                                  question

  Retrieval relevance     Retrieved documents vs  Checks whether search
                          question                found useful
                                                  information
  -----------------------------------------------------------------------

The first three checks do not all require a reference answer;
correctness does.

### Structured grader output

A Pydantic model can define the grader response:

``` python
from pydantic import BaseModel

class Grade(BaseModel):
    explanation: str
    passed: bool
```

The explanation records the reason, while `passed` gives a boolean
verdict.

### Retrieval measurements

**Hit Rank**

The position of the first retrieved chunk containing the expected
needle.

-   `1` -- found in the first retrieved chunk.
-   `2` -- found in the second.
-   `3` -- found in the third.
-   `None` -- not found in the returned chunks.

**Hit Rate @3**

The fraction of questions whose expected text appears in the top three
retrieved chunks.

\[ HitRate@3 = `\frac{\text{Queries with a hit in top 3}}`{=tex}
{`\text{Total queries}`{=tex}} \]

**Mean Reciprocal Rank (MRR)**

Measures how highly the expected text is ranked.

\[ MRR = `\frac{1}{N}`{=tex}
`\sum`{=tex}\_{i=1}\^{N}`\frac{1}{rank_i}`{=tex} \]

A query with no hit contributes zero.

### Judge-based vs label-based checks

  Judge-based               Label-based
  ------------------------- -------------------------------------
  Correctness               Hit Rate
  Groundedness              MRR
  Answer relevance
  Retrieval relevance
  Uses an LLM judge         Uses expected text labels and ranks
  Can be wrong or lenient   Depends on label quality

### Evaluation best practices

-   Test with questions representative of real users.
-   Use the same test set after every change.
-   Inspect individual failures, not only aggregate scores.
-   Spot-check LLM judge verdicts manually.
-   Compare retrieval and answer quality separately.
-   Use regression tests before releasing changes.

Tools such as **RAGAS** and **DeepEval** provide additional evaluation
metrics and workflows.

------------------------------------------------------------------------

## Project: Chat with Your Documents

The document-chat project combines document loading, chunking,
embeddings, FAISS, conversational retrieval, and answer generation.

### Main design

The project has two main entry points.

#### 1. `build_index()`

Builds the document index once:

1.  Downloads PDFs from URLs.
2.  Loads selected pages.
3.  Splits pages into chunks.
4.  Generates Gemini embeddings.
5.  Creates a FAISS index.
6.  Saves the index to disk.

On later runs, the saved index is loaded instead of embedding all
documents again.

#### 2. `chat(question)`

Handles each conversation turn:

1.  Condenses the question using chat history when needed.
2.  Retrieves the top chunks from the saved FAISS index.
3.  Builds context with source filenames and page numbers.
4.  Asks the LLM to answer only from the retrieved context.
5.  Updates conversation history.
6.  Returns the answer and source references.

### Project flow

``` text
INDEXING (usually once)
PDFs
 |
 v
Load selected pages
 |
 v
Split into chunks
 |
 v
Gemini embeddings
 |
 v
FAISS index
 |
 v
Save index to disk


CHAT (repeated for each question)
Question + History
 |
 v
Condense follow-up question
 |
 v
Retrieve top chunks from saved index
 |
 v
Answer using retrieved context only
 |
 v
Return answer + sources
 |
 v
Update chat history
```

### Important project considerations

-   A saved index is not automatically updated when source PDFs change.
-   Rebuild the index after changing the source documents or selected
    pages.
-   Page numbers shown to users may need conversion because PDF loaders
    commonly use zero-based page indices.
-   Retrieval can return chunks even when none contains the answer. The
    application must still be instructed to say when the information
    cannot be found.
-   A user interface should avoid showing misleading source references
    when the model declines to answer.
-   Only load trusted FAISS index folders when dangerous deserialization
    is enabled.

------------------------------------------------------------------------

## Project Structure

A suggested repository structure:

``` text
building-rag-applications/
│
├── README.md
│
├── 01 - RAG Fundamentals/
│   └── examples/
│
├── 02 - Document Loading and Chunking/
│   └── examples/
│
├── 03 - Embeddings and Vector Stores/
│   └── examples/
│
├── 04 - RAG Pipeline/
│   └── examples/
│
├── 05 - Better Retrieval/
│   └── examples/
│
├── 06 - Conversational RAG/
│   └── examples/
│
├── 07 - Agentic RAG/
│   └── examples/
│
├── 08 - Vectorless RAG/
│   └── examples/
│
├── 09 - RAG Evaluation/
│   └── examples/
│
├── .gitignore
└── pyproject.toml
```

The folders can be adjusted as the implementations grow. Do not commit
downloaded private documents, generated indexes, or API keys unless
there is a specific reason and permission to do so.

------------------------------------------------------------------------

## Environment Setup

This project uses Python and `uv` for dependency management.

### 1. Create a virtual environment

``` bash
uv venv
```

### 2. Install dependencies

``` bash
uv add langchain langchain-groq langchain-google-genai langchain-community langchain-text-splitters faiss-cpu pypdf python-dotenv
```

### 3. Activate the environment (Windows)

``` powershell
.venv\Scripts\activate
```

### 4. Run a Python file

``` powershell
uv run python your_file.py
```

------------------------------------------------------------------------

## Environment Variables

Create a `.env` file in the project root:

``` env
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_api_key
```

Use `python-dotenv` to load the values:

``` python
from dotenv import load_dotenv

load_dotenv()
```

**Security:** Never commit `.env` or share API keys publicly. Add `.env`
to `.gitignore`.

Suggested `.gitignore`:

``` gitignore
.env
.env.*
!.env.example
.venv/
__pycache__/
*.py[cod]
.vscode/
paper_index/
*.faiss
*.pkl
```

If you intentionally want to version a small, trusted sample index,
adjust these ignore rules carefully.

------------------------------------------------------------------------

## Important Notes

-   Embeddings represent text as vectors; they are not the original
    text.
-   The same embedding model should be used for indexing and query
    embedding in a vector retrieval setup.
-   Chunk size and overlap affect retrieval quality.
-   Increasing `k` returns more chunks, but too much context can add
    noise.
-   A similarity score is not automatically a confidence percentage.
-   Groundedness and correctness measure different things.
-   RAG reduces the need to retrain an LLM when external documents
    change, but the index must be refreshed.
-   A fluent answer is not proof that retrieval or generation is
    correct.
-   Evaluation should use a representative test set, not only a few
    demonstration questions.

------------------------------------------------------------------------

## Learning Outcomes

After completing this section, I aim to be able to:

-   Explain the complete RAG architecture.
-   Load PDFs and other documents with LangChain.
-   Split documents into meaningful chunks.
-   Generate and understand embeddings.
-   Build and persist vector stores using FAISS.
-   Create retrievers and RAG chains.
-   Improve retrieval using keyword, hybrid, reranking, and MMR
    approaches.
-   Build conversational RAG with chat history.
-   Understand agentic and vectorless RAG.
-   Evaluate RAG using judge-based and retrieval metrics.
-   Build a document-chat application that returns answers with sources.

------------------------------------------------------------------------

## Resources

-   [LangChain Documentation](https://docs.langchain.com/)
-   [FAISS Documentation](https://faiss.ai/)
-   [Groq Documentation](https://console.groq.com/docs/overview)
-   [Google AI Studio](https://aistudio.google.com/)
-   [RAGAS Documentation](https://docs.ragas.io/)
-   [DeepEval Documentation](https://docs.confident-ai.com/)

------------------------------------------------------------------------

## Progress

This repository is a learning and implementation record. Concepts and
code will be refined as I complete the practical projects and test them.

**Focus:** Learn the fundamentals, implement each component, understand
the complete workflow, and build reliable RAG applications.
