# Day 11: Retrieval-Augmented Generation (RAG) 

![Rag Chatbot](<images/Rag Chatbot.png>)

Retrieval-Augmented Generation (**RAG**) connects a Large Language Model (LLM) to an external knowledge base—such as course notes, PDFs, or project documentation—at query time. Instead of relying solely on memorized training data, the system retrieves relevant passages first, injects them into the prompt, and asks the model to answer using those passages with verifiable sources.

This module ties together the earlier building blocks of **StudyBuddy**: document loading (Day 07), text splitting and embeddings (Day 08), and vector stores and retrievers (Day 09).

---

## 1. Closed-Book vs. Open-Book (and Where Fine-Tuning Fits)

A helpful mental model is comparing two exam formats:

- **Closed-book (Plain LLM):** Answers strictly from **parametric memory**—knowledge compressed inside static model weights during pretraining. It cannot inspect private files, updated syllabi, or recent edits. When asked about facts outside its training data or ambiguous local terminology, a plain LLM typically fills the gap with fluent, plausible guesses rather than declining.
- **Open-book (RAG):** Separates **reasoning** (the LLM) from **knowledge storage** (your external vector database, or **non-parametric memory**). At query time, the application looks up relevant excerpts and places them right in front of the model, letting it synthesize an answer grounded in your own materials.
- **Where fine-tuning fits:** Fine-tuning adjusts model weights directly and is better suited to teaching *style, structure, tone, or task-specific reasoning* than storing fast-changing facts. In practice, RAG and fine-tuning are complementary rather than mutually exclusive.

### Comparison Matrix

*Exact latency, cost, and accuracy vary by model size, document domain, hardware (cloud API vs. local Ollama), and retrieval configuration.*

| Dimension | Plain LLM (Closed-Book) | Fine-Tuning | RAG (Open-Book) |
| :--- | :--- | :--- | :--- |
| **Primary knowledge source** | Static training weights | Base weights + additional training set | External indexed files (vector store) |
| **Updating facts or notes** | Requires retraining by provider | Requires a new training run | Re-index only new or edited files |
| **Out-of-scope behavior** | Often guesses from general memory | Can still guess on unseen facts | Can decline explicitly when context is absent |
| **Source traceability** | Low (no direct file/page link) | Low (facts blend into weights) | High (links back to file, page, and chunk) |
| **Access control & privacy** | Shared model knowledge | Knowledge baked into deployed weights | Filter retrieval per user, folder, or course |
| **Main failure surfaces** | Generation (hallucination / staleness) | Overfitting, data drift, generation | Ingestion, splitting, embedding, retrieval, or generation |
| **Strongest fit** | General reasoning, drafting, coding | Consistent output style, domain jargon | Private Q&A, study notes, evolving docs |

**Architectural trade-off:** Moving from closed-book to open-book shifts complexity out of model training and into the **data pipeline**. Because RAG relies on multiple connected stages, a wrong answer can originate from bad PDF extraction, poor chunking, weak retrieval, or generation drift—not just the LLM itself.

---

## 2. RAG Architecture: Two Pipelines & Three Online Steps

Production RAG systems separate work into two distinct phases so user queries stay fast:

- **Offline Indexing (Ingestion Pipeline):** Runs only when files are added, modified, or deleted (`Load → Split → Embed → Store`).
- **Online Query Execution:** Runs on each user question (`Retrieve → Augment → Generate`).

### The Three Online Steps

1. **Retrieve (`Input prompt → Embedding model → Vector database → Retrieved context`)**
   - The user's `Input prompt` is converted into a numeric vector using the **same embedding model** that indexed the documents (for example, `sentence-transformers/all-MiniLM-L6-v2` producing 384-dimensional vectors). Mixing different embedding models breaks vector-space alignment and degrades relevance.
   - The `Vector database` searches for the top-*k* matching chunks using either:
     - **`similarity`:** Closest vector neighbors; fast and effective for pinpoint fact lookups.
     - **`mmr` (Maximal Marginal Relevance):** Balances query relevance with diversity across results (`fetch_k`, `lambda_mult`) so overlapping chunks do not crowd out distinct concepts.
   - Optional controls as a collection grows include **metadata pre-filtering** (restricting search to a specific subject or PDF), **minimum score thresholds** calibrated on real test queries, **hybrid search** (combining dense embeddings with lexical BM25 keyword matching for exact acronyms or codes), and **cross-encoder reranking** of candidate chunks before sending them to the LLM.

2. **Augment (`Input prompt` + `Retrieved context` → Augmented Prompt)**
   - Each retrieved `Document` is formatted into readable text carrying its provenance labels (file name, page number, and optionally a chunk number like `[1]`, `[2]`).
   - That formatted `Retrieved context` is placed alongside the original `Input prompt` inside a `ChatPromptTemplate`, separated with clear delimiters (for example, triple quotes `"""` or structured labels).
   - **Context budget & ordering:** Passing too many large chunks raises token cost and prompt-evaluation latency (especially noticeable on local CPU-bound models). Long prompts can also suffer from the **"lost in the middle"** effect, where models attend more strongly to details near the beginning and end of the context window than passages buried in the center.
   - **Prompt-injection hygiene:** Retrieved documents can contain imperative text (such as instructions inside a scraped web page or PDF exercise). Framing the context explicitly as *untrusted reference data, not instructions* reduces the chance of stray document text overriding the system prompt.

3. **Generate (`Augmented Prompt → Large language model → Generated output`)**
   - The `Large language model` reads both the question and the supplied `Retrieved context` together to synthesize the `Generated output`.
   - **Temperature tuning:** Lower temperature settings (roughly `0.0` to `0.2`) typically favor faithful, repeatable extraction from notes, whereas higher temperatures encourage creative paraphrasing that can drift away from the source text.
   - **Streaming vs. blocking:** Calling `.stream()` (paired with `st.write_stream()` in Streamlit) displays tokens incrementally as they arrive instead of making the user wait for the full paragraph via `.invoke()`.

---

## 3. Grounding (Anchoring Answers to Context)

**Grounding** means instructing the model to treat the retrieved excerpts as its sole source of truth for factual claims—for example:

> *"Answer the user's question only using the reference excerpts inside the Context section below. Do not rely on outside knowledge."*

### Why Grounding Matters for Study Apps

- Preserves **local fidelity**: keeps answers faithful to the exact definitions, conventions, formulas, and scope used in your class notes or textbooks rather than blending in generic internet terminology.
- Surfaces **gaps early**: makes missing material visible instead of papering over it with memorized facts.
- Improves **consistency**: keeps repeated runs more predictable when anchored to low-temperature generation over the same retrieved chunks.

### Common Grounding Failure Modes

*Frequency and severity depend on model family, parameter count, prompt clarity, and retrieved chunk quality.*

| Failure Mode | What Happens | Practical Mitigation |
| :--- | :--- | :--- |
| **Parametric memory leakage** | Model quietly mixes pretraining facts with thin context | Lower temperature (`0.0–0.2`), tighten system wording, explicitly forbid outside facts |
| **Unsupported synthesis** | Model connects two separate facts into a conclusion neither chunk states | Require inline chunk citations (`[1]`, `[2]`) and ask it to stick closely to stated facts |
| **Contradictory chunks** | Two indexed docs disagree (e.g., old vs. updated syllabus) | Instruct the model to report both statements and cite each source rather than picking silently |
| **Partial-coverage blur** | Context answers part A of a question, so the model invents part B | Tell it to answer supported parts directly and label what the notes do not cover |
| **Vague retrieval drift** | Low-relevance chunks trigger loose guessing | Inspect retrieved `docs`, tune `k` / `mmr`, or apply a calibrated similarity cutoff |

**Important caveat:** Prompt-level grounding is a strong behavioral nudge, not a hard guarantee. Smaller local models in particular may occasionally fall back on memorized facts when retrieved chunks are noisy, contradictory, or only tangentially related.

---

## 4. Showing Sources (File, Page & Reliable Citations)

Citations turn an LLM reply from a black-box assertion into a verifiable study aid. When learners can see which file and page support an answer, they can jump straight to the original passage, review surrounding diagrams or examples, and catch subtle misinterpretations.


---

## 5. Saying "I Don't Know" (Safe Refusal & Gap Diagnostics)

Most chat LLMs undergo instruction tuning and RLHF aimed at being broadly helpful. That training creates a strong bias toward giving *some* answer even when `Retrieved context` does not cover the question.

### Writing an Effective Refusal Rule

- **Provide a concrete fallback phrase:** Ambiguous advice like *"be honest if unsure"* often fails. Give an exact response to use when evidence is absent:
  > *"If the answer is not present in the Context, reply exactly: 'I don't know from these notes.'"*
- **Handle partial coverage explicitly:** Instruct the model to answer the supported part of a multi-part question and state clearly which part is missing from the context, avoiding both over-refusal and silent guesswork.
- **Avoid conflicting instructions:** Combining *"be thorough and creative"* with *"answer only from the context"* sends mixed signals. Keep grounding instructions clear and consistent.

### Treating "I Don't Know" as a Diagnostic Signal

An honest refusal is useful feedback rather than a broken system. Inspect the retrieved `docs` alongside the refusal to classify the root cause:

| Gap Type | Symptom | Typical Fix |
| :--- | :--- | :--- |
| **Coverage gap** | The topic is absent from all indexed files | Upload or add the missing notes and re-index |
| **Ingestion / parsing gap** | The file exists, but extracted text is garbled or empty (scanned PDFs, complex tables, CFF Type1 fonts) | Inspect `page_content`; add OCR or optional parsers such as `fonttools` |
| **Chunking gap** | Key answer is split across two chunks or separated from its heading | Tune `chunk_size` / `chunk_overlap` or split by section/Markdown headers |
| **Retrieval gap** | The right chunk is in the vector store but missed top-*k* | Increase `k`, switch to `mmr`, rephrase the query, or add hybrid search |
| **Over-refusal (false negative)** | The right chunk *was* retrieved, yet the model refused anyway | Check prompt wording for excessive strictness, verify chunk formatting, or test a stronger model |

### Quick 4-Question Sanity Test

Whenever you change chunk sizes, embedding models, or prompts, test four quick cases against your indexed notes:

1. **In-scope fact:** Directly answered in a single chunk (checks retrieval + formatting + citation).
2. **Multi-chunk synthesis:** Requires combining two concepts from different pages (checks `k` and `mmr`).
3. **Partial-coverage question:** Half covered in your notes, half missing (checks honesty without over-refusing).
4. **Out-of-scope question:** Clearly unrelated to your notes (e.g., asking AI study notes for tax deadlines—checks refusal behavior).

---

## 6. RAG Input Example with its Output 

### Input
```python
Questions = ["What is a data transformation?", 
             "What is Income tax return?",
             "What are the methods of Monitoring and Benchmarking?",
             "What is directed acyclic graph?", 
             "What is asset depreciation?"]

answers = rag_chain.batch(Questions)

for i, (question, answer) in enumerate(zip(Questions, answers), start=1):
    print(f"Q{i}: {question}")
    print(f"A{i}: {answer}")
    print("-" * 50)
```

### Output
```text
Q1: What is a data transformation?
A1: A data transformation is the process of manipulating and enhancing data—taking it from a raw or near‑pristine state and applying one or many operations (such as filtering, restructuring, or enriching) to move it closer to its intended use and turn it into a valuable asset for the business. 【Understanding_ETL_Data_Pipelines_for_Modern_Data_Architectures.pdf p.36】
--------------------------------------------------
Q2: What is Income tax return?
A2: I don't know from these notes.  

Sources: Understanding ETL Data Pipelines for Modern Data Architectures (all referenced pages).
--------------------------------------------------
Q3: What are the methods of Monitoring and Benchmarking?
A3: The notes describe **monitoring and benchmarking** as a set of observable practices that keep a data pipeline healthy. The methods mentioned are:

1. **Logging** – Make logging mandatory for every system, log verbosely, and codify logging best‑practice (libraries, what to log).  
2. **Continuous monitoring** – Observe data as it moves through ingestion, transformation, and storage, and set up alerts so the team is notified as soon as something breaks.  
3. **Benchmarking** – Measure performance and other key metrics (e.g., latency, throughput) so you can compare current behavior against expected baselines and spot regressions.  
4. **Error handling & alerting** – Handle errors gracefully when they arise and trigger alerts to the team, preventing undiscovered issues from affecting business decisions.  

Together, these practices make a system “observable,” improve maintainability, and lower the cost of broken data.  

**Sources**  
- Understanding ETL Data Pipelines, p. 74‑76 (observability vs. monitoring/benchmarking, logging importance, error handling, alerting).  
- Understanding ETL Data Pipelines, p. 74 (definition of observable systems and their benefits).
--------------------------------------------------
Q4: What is directed acyclic graph?
A4: A **directed acyclic graph (DAG)** is a graph‑based representation of a workflow in which:

* **Directed** – the edges (or “dependencies”) have a specific direction, showing the order in which tasks (the nodes) must be executed.  
* **Acyclic** – the graph contains no cycles; once you move from one task to the next you can never return to a previous task within the same run (e.g., you can go 1 → 2 → 5, but you will never see 5 → 1).

In data engineering, DAGs are used to map out and orchestrate pipelines, ensuring that each step (such as data collection, cleaning, transformation, and loading) occurs in a well‑defined, repeatable order. They provide order, control, and repeatability for complex workflows and serve as the blueprint for visualizing and managing task dependencies.  

**Sources**  
- Understanding ETL Data Pipelines for Modern Data Architectures, p.57 – description of directed and acyclic properties and their role in data workflows.  
- Understanding ETL Data Pipelines for Modern Data Architectures, p.55‑56 – explanation of DAGs as “trees” of data execution and their use in orchestration.
--------------------------------------------------
Q5: What is asset depreciation?
A5: I don't know from these notes.  

**Sources:** None – the provided excerpts do not contain information about asset depreciation.
```


---

## 7. Operational & Debugging Best Practices

- **Keep indexing separate from querying:** Run `build_index()` only when files are added or updated. `get_retriever()` should open the persisted vector store directly rather than re-running `PyPDFLoader` or web scrapers on every startup (which slows queries down and can repeat parser warnings such as missing `fontTools` for embedded CFF Type1 PDF fonts).
- **Guard script-level code:** Wrap demo prints, test queries, and loader runs in `if __name__ == "__main__":` so importing `get_retriever` or `load_all` does not trigger slow side effects.
- **Inspect retrieval before blaming the LLM:** Print the retrieved `docs` (source, page, character length, and preview) when an answer looks wrong or unexpectedly prints summaries—it quickly separates ingestion/retrieval bugs from generation issues.
- **Cache heavy loaders in UI apps:** Wrap `get_llm()`, `get_embeddings()`, and `get_retriever()` with `@st.cache_resource` in Streamlit so weights and database connections stay alive across reruns.
- **Cut unnecessary startup network checks:** Once embedding weights are cached locally, setting `HF_HUB_OFFLINE=1` can skip online Hugging Face Hub checks at startup.

---

## Key Takeaways

- **RAG changes the contract:** A closed-book LLM recalls static training memory; an open-book RAG pipeline separates reasoning (LLM) from evolving local knowledge (your vector store).
- **Three online steps (`Retrieve → Augment → Generate`)** run on top of an **offline ingestion pipeline** (`Load → Split → Embed → Store`).
- **Grounding reduces drift**, though prompt rules act as nudges rather than absolute guarantees—pair them with low temperature, clean delimiters, and retrieval inspection.
- **Verifiable citations beat trust:** Adjust 0-indexed PDF pages (`page + 1`), keep paths readable, and return `docs` programmatically alongside `answer` so citations reflect what was actually retrieved.
- **"I don't know" is a feature:** Explicit fallback phrasing turns missing coverage, parsing issues, and retrieval misses into clear, fixable signals instead of silent guesses.