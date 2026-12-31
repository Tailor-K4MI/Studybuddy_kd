# Day 09: Vector Stores, Indexing & Retrievers (Similarity vs. MMR)

![Vector Stores and Retrievers](<images/Vector Stores and Retrievers.png>)

Once documents are split into chunks and paired with an embedding model, three components turn raw vectors into searchable context for **RAG (Retrieval-Augmented Generation)**: **vector stores**, **incremental indexing**, and **retrievers** (with **similarity** vs. **MMR** search).

---

## 1. Vector Stores (Bridging Chunks & Search)

Your `get_embeddings()` function is a factory (just like `get_llm()`)—it returns a reusable embedding model rather than taking `docs` directly. A **vector store** connects your `chunks` and `emb` model by calling `embed_documents()` internally and storing each vector alongside its chunk text and `metadata`.

- **`InMemoryVectorStore`:** Ships inside `langchain-core` (no extra install needed) and handles cosine similarity in memory—great for prototyping.
- **`Chroma` / `FAISS`:** Dedicated vector stores used when your dataset grows or you want vectors persisted to disk between runs, following the same `.from_documents()` and `.similarity_search_with_score()` patterns.

### Quick Setup (`InMemoryVectorStore`)

```python
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from studybuddy.loaders import load_all



store = Chroma(
    collection_name="studybuddy",
    embedding_function=get_embeddings(),
    persist_directory="./chroma_db",       # saved to disk
)


docs = load_all("data")
chunks = split_docs(docs)

if not chunks:
    raise ValueError("No documents loaded from 'data'.")

emb = get_embeddings()


results = store.similarity_search_with_score("What are the basics of ETL pipeline?", k=3)
for doc, score in results:
    print(f"Score: {score:.3f} | Source: {doc.metadata.get('source')}")
    print(doc.page_content[:200], "\n")
```

*(LangChain separates `embed_documents()` for batches of document text from `embed_query()` for single search queries, allowing models to apply query-specific formatting when needed.)*

---

## 2. Indexing Documents & Handling New Files

### Checking If the Whole Store Is Empty

```python
def build_index():
    if not store.get(limit=1)["ids"]:  # only index once (store is empty)
        store.add_documents(split_docs(pdf))
```

*(Note: watch out for missing closing parentheses on the `add_documents(...)` line.)*

In Chroma's `.get()` API, `store.get(limit=1)["ids"]` only checks whether the collection has **at least 1 chunk total**:

- **First run (empty store):** Returns `[]` → `not []` is `True` → indexes the first file.
- **Every later run (even with a new file):** Returns an existing ID like `["abc-123"]` → `not ["abc-123"]` is `False` → `add_documents()` is skipped, ignoring any newly added PDFs.

This empty-store check only works well for a **fixed, static dataset**—or when paired with a manual **"Rebuild Index"** button in Streamlit that clears the collection before re-adding documents.

### Per-File `source` Metadata Check

To pick up newly added files while skipping ones already indexed, check each document's `source` metadata (set automatically by loaders like `PyPDFLoader` and `TextLoader`):

```python
def build_index(store, docs):
    """Index only documents whose 'source' isn't already in the store."""
    # Group docs by source file (since a PDF returns one Document per page)
    docs_by_source = {}
    for doc in docs:
        source = doc.metadata.get("source")
        docs_by_source.setdefault(source, []).append(doc)

    added_chunks = 0
    for source, source_docs in docs_by_source.items():
        # Ask Chroma if any chunk already exists for this specific file
        existing = store.get(where={"source": source}, limit=1)
        if not existing["ids"]:
            chunks = split_docs(source_docs)
            store.add_documents(chunks)
            added_chunks += len(chunks)

    return added_chunks
```

*Limitation:* If you edit or overwrite an existing file under the same filename, its `source` already exists in the store, so it won't re-index automatically.


---

## 3. Retrievers (`.as_retriever()`)

A **retriever** wraps your vector store in a standardized LangChain **`Runnable`** interface: pass a **query string** in, get a **`list[Document]`** out.

- **Decouples storage from generation:** Storage-specific APIs (`add_documents`, `get`, `delete`) stay hidden behind `.invoke(query)`, which pipes cleanly into LCEL chains (`retriever | format_docs | prompt | llm`).
- **Easy to swap later:** Because retrievers share the same interface, you can switch to a keyword retriever (like BM25) or a hybrid retriever without rewriting downstream chain logic.

```python
retriever = store.as_retriever(search_kwargs={"k": 4})
diverse = store.as_retriever(search_type="mmr", search_kwargs={"k": 4})
```

*(Python catch: keep both lines aligned at the same indentation level to avoid an `IndentationError`.)*

---

## 4. Similarity Search vs. Diverse Retrieval (MMR)

### 1. `similarity` (Default)

`store.as_retriever(search_kwargs={"k": 4})` defaults to `search_type="similarity"` and returns the **top 4** chunks whose vectors are closest to the query vector.

- **Trade-off:** Because `chunk_overlap=200` creates overlapping text—and study notes often repeat definitions—the 4 closest chunks can say nearly the same thing, crowding out other relevant details.

### 2. `mmr` (Maximal Marginal Relevance)

`store.as_retriever(search_type="mmr", search_kwargs={"k": 4})` balances **relevance to the query** against **diversity among the chosen chunks**:

1. Fetches a larger candidate pool of `fetch_k` relevant chunks (commonly defaults to `20` in LangChain vector stores like Chroma).
2. Selects the single chunk most similar to the user's query.
3. For each remaining slot up to `k=4`, scores leftover candidates with:

$$\text{MMR} = \arg\max_{d_i \in R \setminus S} \left[ \lambda \cdot \text{Sim}(d_i, q) - (1 - \lambda) \cdot \max_{d_j \in S} \text{Sim}(d_i, d_j) \right]$$

- $\text{Sim}(d_i, q)$ rewards candidates relevant to the **query** $q$.
- $\max_{d_j \in S} \text{Sim}(d_i, d_j)$ penalizes candidates that look too similar to **chunks already selected** ($S$).
- $\lambda$ (`lambda_mult`, typically defaulting to `0.5`) controls the balance: `1.0` behaves like pure similarity search, while `0.0` prioritizes maximum diversity.

### Side-by-Side Comparison

*(Exact speed and overlap behavior vary by dataset size and vector store implementation.)*

| Feature | `similarity` (Default) | `mmr` (Maximal Marginal Relevance) |
| :--- | :--- | :--- |
| **Selection Goal** | Top `k` closest matches to the query | Top `k` chunks that are both relevant *and* distinct |
| **Redundancy Risk** | Higher (overlapping or duplicate chunks can dominate) | Lower (penalizes chunks similar to ones already picked) |
| **Key Parameters** | `k` (number of results) | `k`, `fetch_k` (candidate pool), `lambda_mult` (`0.0` to `1.0`) |
| **Speed** | Slightly faster (single nearest-neighbor lookup) | Slightly slower (extra diversity scoring over `fetch_k`) |
| **Best For** | Pinpoint fact lookup (e.g., *"What is the cosine similarity formula?"*) | Broad or multi-part questions (e.g., *"How do LLMs manage chat history?"*) |

### Concrete Example

If your notes cover sliding windows across 3 paragraphs, token trimming in 1 paragraph, and summarization in 1 paragraph, asking *"What is data ingestion?"* typically behaves like this:

- **`retriever` (`similarity`, `k=4`):** Often returns the 3 overlapping sliding-window chunks plus 1 other chunk, missing a strategy.
- **`diverse` (`mmr`, `k=4`):** Usually grabs 1 strong sliding-window chunk, then favors token trimming, summarization, and `SystemMessage` separation—giving fuller coverage inside the same 4-chunk budget.

---

## 5. Testing & Tuning Both Retrievers

```python
retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
diverse = store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 20,      # candidate pool fetched before reranking (at least k)
        "lambda_mult": 0.5, # 1.0 = pure relevance, 0.0 = max diversity
    },
)

query = "What is data ingestion?"

print("=== Similarity ===")
for doc in retriever.invoke(query):
    print(doc.metadata.get("source"), "|", doc.page_content[:120], "\n")

print("=== MMR ===")
for doc in diverse.invoke(query):
    print(doc.metadata.get("source"), "|", doc.page_content[:120], "\n")
```

---

### Output
```text
=== Similarity ===
data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf | Table of Contents
Introduction. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .  vii
1. Data Ingestion. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .  1
Data Ingestion—Now Versus Then                                                   2
Sources and Targets                                                                             2
Ingestion Considerations                                                                  10
Choosing a Solution                                                                          19
2. Data Transformation. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .  25
What Is Data Transformation?                                                        25
Building a Transformation Solution                                               33
The Future of Data Transformation                                                40 

data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf | since they can take almost any shape imaginable. In this section,
we’ll discuss typical payload characteristics.
Volume
Volume is a pivotal factor in data ingestion decisions, influencing
the scalability of both processing and storage solutions. When
assessing data volume, be sure to consider factors like:
Ingestion Considerations | 15 

data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf | How will the data be stored? Blend of Databricks SQL and external tables in Delta Lake.
Ingestion Considerations
In this section, we outline pivotal data characteristics. While this
list isn’t exhaustive and is influenced by specific contexts, aspects
like frequency, volume, format, and processing emerge as primary
concerns.
10 | Chapter 1: Data Ingestion 

data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf | this guide, we assume that you have an established warehouse or
data lake; therefore, storage will not be a primary topic in this
chapter. Instead, we’ll highlight both best practices for staging and
the hallmarks of ideal storage implementations.
2 | Chapter 1: Data Ingestion 

=== MMR ===
data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf | Table of Contents
Introduction. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .  vii
1. Data Ingestion. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .  1
Data Ingestion—Now Versus Then                                                   2
Sources and Targets                                                                             2
Ingestion Considerations                                                                  10
Choosing a Solution                                                                          19
2. Data Transformation. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .  25
What Is Data Transformation?                                                        25
Building a Transformation Solution                                               33
The Future of Data Transformation                                                40 

data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf | since they can take almost any shape imaginable. In this section,
we’ll discuss typical payload characteristics.
Volume
Volume is a pivotal factor in data ingestion decisions, influencing
the scalability of both processing and storage solutions. When
assessing data volume, be sure to consider factors like:
Ingestion Considerations | 15 

data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf | How will the data be stored? Blend of Databricks SQL and external tables in Delta Lake.
Ingestion Considerations
In this section, we outline pivotal data characteristics. While this
list isn’t exhaustive and is influenced by specific contexts, aspects
like frequency, volume, format, and processing emerge as primary
concerns.
10 | Chapter 1: Data Ingestion 

data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf | Importantly, structure doesn’t equate to quality; it merely signifies
the presence of a schema.
In today’s AI-driven landscape, unstructured data’s value is soaring
as advancements in large language and machine learning models
enable us to mine rich insights from such data. Despite this, humans
16 | Chapter 1: Data Ingestion 
```
## Key Takeaways for RAG

- **Index incrementally:** Check per-file `source` metadata (or SHA-256 content hashes) instead of only checking if the entire store is empty, so newly added or edited files are picked up properly.
- **Tune `lambda_mult` empirically:** Start around `0.5`. Nudge it up toward `0.7–0.8` if MMR pulls off-topic chunks, or down toward `0.3–0.4` if near-duplicate chunks still appear.
- **Small collections look similar:** With fewer than ~10 chunks indexed, `similarity` and `mmr` often return nearly identical sets—MMR becomes more noticeable once you index multiple PDFs or longer notes.
- **Wire straight into your prompt:** Join `[d.page_content for d in docs]` from `retriever.invoke(query)` or `diverse.invoke(query)` into a `{context}` placeholder inside `ChatPromptTemplate` to complete the retrieval-augmented generation step.