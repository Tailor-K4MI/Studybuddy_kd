# Day 12: Getting Started with n8n — Building a 4-Node AI Workflow

Moving from standalone scripts to visual workflows makes it easier to test, inspect, and iterate on AI pipelines. One of the cleanest ways to start with **n8n** is a 4-node workflow that fetches live data from a public API, trims the payload, and passes it into an LLM:

![n8n basic workflow](<images/n8n basic workflow.png>)

`Manual Trigger → HTTP Request → Edit Fields → Basic LLM Chain`

---

## 1. Workflow Overview

*Exact node labels and sub-node options can vary slightly across n8n versions.*

| Step | Node | Purpose | Key Output |
| :--- | :--- | :--- | :--- |
| **1** | **Manual Trigger** | Starts the workflow on demand for testing and debugging | Empty trigger item |
| **2** | **HTTP Request** | Fetches raw JSON from a public API (e.g., Wikipedia summary endpoint) | Full API JSON response |
| **3** | **Edit Fields (Set)** | Filters out noisy metadata and keeps only required fields | `title` and `extract` |
| **4** | **Basic LLM Chain** | Combines fields into a prompt and calls a connected Chat Model | Generated text (`$json.text`) |

---

## 2. Step-by-Step Node Setup

### Node 1: Manual Trigger

Leave the default settings as-is. Using a manual trigger lets you run the workflow on demand and inspect the JSON output at each node before moving to schedules, webhooks, or automated triggers.

### Node 2: HTTP Request (Fetch Live API Data)

Configure this node to fetch a Wikipedia article summary:

- **Method:** `GET`
- **URL:** `https://en.wikipedia.org/api/rest_v1/page/summary/Transformer_(deep_learning_architecture)`
- **Send Headers:** On
  - **Name:** `User-Agent`
  - **Value:** `StudyBuddyLearning/1.0 (contact@example.com)`

*Tip:* Wikipedia's REST API commonly throttles or blocks requests that do not include a descriptive `User-Agent` header.

### Node 3: Edit Fields (Set)

Public APIs return dozens of extra metadata fields (URLs, timestamps, thumbnail links, revision IDs) that bloat prompts without adding value. Trim the response down to only what your LLM needs:

- **Mode:** `Manual Mapping`
- **Include Other Input Fields:** Off *(keeps downstream prompts focused and lighter on tokens)*
- **Fields to Set:**
  - `title` → `{{ $json.title }}`
  - `extract` → `{{ $json.extract }}`

### Node 4: Basic LLM Chain

**Attach a Chat Model sub-node** to the **Model** slot below **Basic LLM Chain** (such as Groq, Ollama, OpenAI, or Gemini).
This node pairs a prompt template with a Chat Model sub-node to turn your extracted JSON into a formatted response:

1. **Source for Prompt:** `Define below`
2. **Prompt (User Message):**

```text
Title: {{ $json.title }}

Extract:
{{ $json.extract }}

Explain this clearly in 3 concise bullet points and include one simple analogy.
```

---

## 3. Chaining Multiple LLM Steps

To build a multi-step pipeline (similar to chaining functions in code), attach a **second `Basic LLM Chain`** node directly after the first one and reference `{{ $json.text }}` from the previous node's output:

- **Chain 1:** Explains or summarizes `{{ $json.title }}` and `{{ $json.extract }}`.
- **Chain 2:** Takes `{{ $json.text }}` and generates follow-up output—for example, key takeaways, flashcards, or quiz questions.

If Chain 2 also needs fields from earlier in the flow, reference them explicitly by node name—such as `{{ $('Edit Fields').item.json.title }}`.

---

## Key Takeaways

- **Start small and observable:** A 4-node flow (`Manual Trigger → HTTP Request → Edit Fields → Basic LLM Chain`) lets you inspect exact JSON payloads at each boundary before scaling up.
- **Filter JSON payloads early:** Keep only the fields your prompt actually needs (e.g., `title` and `extract`) and turn off **Include Other Input Fields** to lower token usage and reduce noise.
- **Chain nodes like modular functions:** Connect multiple `Basic LLM Chain` nodes via `{{ $json.text }}` to split complex prompts into focused, testable stages.
- **Decouple heavy Python stacks over HTTP:** Serving custom Python functions via FastAPI and calling them with an `HTTP Request` node keeps external dependencies isolated from n8n.