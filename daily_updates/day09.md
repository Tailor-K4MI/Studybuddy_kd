# Day 09: Text Splitting, Embeddings & Cosine Similarity


---

![Splitting and Embeddings](<images/Splitting and Embeddings.png>)

---

## Document Loading & Chunking

- **`load_all("data")`:** Reads files from the `data` directory into LangChain `Document` objects.
- **`RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`:** Breaks long documents into chunks of up to 1,000 characters with a **200-character overlap** between adjacent chunks so ideas split at a boundary keep their context. It splits recursively along a hierarchy of separators (paragraphs → lines → spaces → characters) to help avoid cutting mid-word.
- **`print(len(chunks), ...)`:** Prints the total chunk count and previews the first 200 characters of chunk 0. *(Note: `chunks` is not embedded yet in this snippet—the code tests the embedding model on three short sample sentences first.)*

### Generating Embeddings

- **`sentence-transformers/all-MiniLM-L6-v2`:** A lightweight local sentence-embedding model that converts text into a **384-dimensional numeric vector** (a list of 384 floats) capturing semantic meaning.
- **`embed_documents([...])`:** Maps all three sentences into vectors `a`, `b`, and `c` inside the same vector space, where semantically similar texts generally point in similar directions.

### Cosine Similarity

Cosine similarity computes the cosine of the angle $\theta$ between two vectors:

$$\text{cosine}(x, y) = \cos(\theta) = \frac{x \cdot y}{\Vert{}x\Vert{} \, \Vert{}y\Vert{}}$$

- **`np.dot(x, y)`** measures how closely the two vectors align.
- **`np.linalg.norm(x) * np.linalg.norm(y)`** divides out their magnitudes so the score depends on the **angle (direction/meaning)** between them rather than raw vector length.

---

## Example Code

```python
# pip install langchain-text-splitters langchain-huggingface numpy
# The first run downloads a small model (and PyTorch), so give it a few minutes.
import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
#from studybuddy.loaders import load_all

pdf = PyPDFLoader("data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf").load()
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(pdf)
print(len(chunks), "chunks. First one:", chunks[0].page_content[:200])

emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
a, b, c = emb.embed_documents(["Data extraction", "Data ingestion", "I love dogs"])

def cosine(x, y):
    return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))

print(f'''(Data extraction, Data ingestion) : {cosine(a, b)}, 
        (Data extraction, I love dogs) : {cosine(a, c)}, 
        (Data ingestion, I love dogs) : {cosine(b, c)}''')   # the first pair should score higher
```

### Input examples
```text
a, b, c = emb.embed_documents(["Data extraction", "Data ingestion", "I love dogs"])

Output: (Data extraction, Data ingestion) : 0.4219773157483934, ----> related topics
        (Data extraction, I love dogs) : 0.051544272275742466,  ----> unrelated topics
        (Data ingestion, I love dogs) : 0.062201071450489365    ----> unrelated topics 
```


---

## Cosine Similarity Ranges (General Guidelines)

Cosine similarity spans **`-1.0` to `+1.0`**. Exact boundaries vary significantly by embedding model, text length, and whether you compare two short sentences or a short query against a 1,000-character chunk—treat the table below as a general rule of thumb:

| Cosine Score | Approx. Angle ($\theta$) | Meaning | Typical Interpretation in RAG |
| :--- | :--- | :--- | :--- |
| **`0.90` to `1.00`** | ~0°–26° | Identical or near-exact paraphrases | Very strong match / possible duplicate chunk |
| **`0.70` to `0.89`** | ~27°–46° | Strongly related, same core concept | Strong, high-confidence match |
| **`0.40` to `0.69`** | ~47°–66° | Moderately related / overlapping topic | Common range for valid query-to-chunk matches |
| **`0.10` to `0.39`** | ~67°–84° | Weakly related | Often noisy, though possible with short queries or certain models |
| **`-0.10` to `0.09`** | ~85°–96° | Unrelated (near perpendicular) | Different topics (e.g., dogs vs. tax deadlines) |
| **`-1.00` to `-0.11`** | ~97°–180° | Opposite direction | Rare in standard sentence-embedding spaces; usually unrelated noise |

---

## Key Takeaways 

- **No single universal cutoff:** Some embedding models spread scores broadly across `0.0` to `0.9`, while others cluster scores into a tighter band.
- **Prioritize relative ranking first:** Start by retrieving the top-*k* highest-scoring chunks rather than guessing a rigid threshold upfront.
- **Calibrate on your own data:** If you add a minimum similarity filter, tune it by testing real queries against your actual `chunks` from `data/`.
- **Preserve overlap when splitting:** Keeping a ~10–20% `chunk_overlap` (e.g., `200` on `chunk_size=1000`) helps prevent context loss at chunk edges.
