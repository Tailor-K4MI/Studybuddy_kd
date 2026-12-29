# Day 08: Load Your Documents and Summarize Them in LLMs

![Chatting with documents](<images/Chat with documents.png>)
Loading and summarizing documents is how you bring external files (PDFs, text files, Markdown, web pages) into an LLM pipeline so the model can read and condense them—without manually copy-pasting text into a prompt.

In LangChain, this follows a three-step pipeline: **Load → Split (if needed) → Summarize**.

---

## 1. Load Your Documents (Document Loaders)

LLMs only understand plain text, not raw `.pdf` or `.docx` binaries. **Document Loaders** extract text from a source and wrap it into a standardized LangChain `Document` object with two fields:

- **`page_content`:** The extracted text (e.g., one page of a PDF).
- **`metadata`:** Extra info such as `source` (filename or URL) and `page` number.

### Common Loaders (`langchain-community`)

- **`PyPDFLoader`** — Loads PDFs (returns one `Document` per page).
- **`TextLoader`** — Loads `.txt` or `.md` files.
- **`WebBaseLoader`** — Scrapes and loads live web pages.

---

## 2. Split & Summarize (Handling Context Window Limits)

Short documents (like a 2-page PDF or class notes) can fit into a single prompt. Larger documents (like a 100-page textbook) exceed the model's **context window**, degrade quality, and spike token costs.

To handle larger files, split them using a **Text Splitter** (such as `RecursiveCharacterTextSplitter`) and choose one of three summarization strategies:

| Strategy | How It Works | Best For |
| :--- | :--- | :--- |
| **Stuff** | Combines all text into **one** prompt and asks the LLM to summarize it. | Short documents that easily fit in the context window. Fast & cheap (1 LLM call). |
| **Map-Reduce** | Splits the doc into chunks, summarizes each chunk independently (*Map*), then combines all chunk summaries into a final summary (*Reduce*). | Large documents (books, long reports). Supports parallel chunk processing. |
| **Refine** | Summarizes chunk 1, then passes `[current summary + chunk 2]` to update it, repeating through the end. | Documents where narrative flow and context between sections matter. Slower (strictly sequential). |

---

## 3. Python Examples (Load + Summarize with LCEL)

Install the required packages:

```bash
pip install langchain-community pypdf langchain-text-splitters
```

### Approach A: "Stuff" (Best for Short-to-Medium PDFs)

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from studybuddy.llm import get_llm

# 1. Load the PDF (returns a list of Document objects, one per page)
pdf = PyPDFLoader("data/Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf").load()  
web_docs = WebBaseLoader("https://en.wikipedia.org/wiki/Large_language_model").load()

# 2. Build a summarization chain
prompt = ChatPromptTemplate.from_template("Summarise for a beginner in 5 bullets:\n\n{text}")
summarise = prompt | get_llm() | StrOutputParser()

# 3. Run the summary
print("\n\n-----------------------------------Web-doc Summary--------------------------------\n\n")
# Stuff: everything in one prompt (short text only)
print(summarise.invoke({"text": web_docs[0].page_content[:8000]}))
```

### Approach B: Map-Reduce (Best for Large Documents)

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Split into manageable chunks with slight overlap to preserve context
splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
chunks = splitter.split_documents(pdf)

# Map step: summarize each chunk independently
chunk_summaries = [
    summarise.invoke({"text": chunk.page_content}) for chunk in chunks
]

# Reduce step: combine all chunk summaries into one final summary
final_summary = summarise.invoke({"text": "\n\n".join(chunk_summaries)})
print("\n\n-----------------------------------Pdf Summary--------------------------------\n\n")
print(final_summary)
```

---

## Key Best Practices

- **Start with Stuff:** Modern models have large context windows—only move to Map-Reduce when your document exceeds the limit (or when using a smaller local Ollama model with a tighter context window).
- **Use `chunk_overlap`:** Keep a 10–15% overlap (e.g., `chunk_size=2000, chunk_overlap=200`) so sentences or ideas split at a chunk boundary don't lose context.
- **Preserve `metadata`:** Keeping `doc.metadata["page"]` and `doc.metadata["source"]` intact sets up the exact foundation needed when scaling up to **RAG (Retrieval-Augmented Generation)** with page citations.