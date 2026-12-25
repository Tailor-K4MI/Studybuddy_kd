# Day 4: Prompt templates & AI Workflow vs Agents.


A practical guide to structuring reusable prompts with **Prompt Templates** and understanding when to build a deterministic **AI Workflow** versus an autonomous **AI Agent**.

---
![Prompt templates](<images/Prompt Templates.png>)

## 1. Prompt Templates

A **Prompt Template** is a reusable blueprint for generating prompts. Instead of hardcoding a full string every time you call an LLM, you write a fixed instruction with **placeholders** (variables) that get filled in dynamically at runtime—similar to Python f-strings, but built specifically for LLM workflows.

### Why Use Prompt Templates?
- **Reusability:** Write the prompt structure once and reuse it with different user inputs.
- **Consistency:** Keep formatting, tone, and constraints identical across every call.
- **Clean Code:** Separate your prompt engineering from your application logic.
- **Composable (LCEL):** In LangChain, templates are `Runnable` objects, meaning you can pipe them directly into a model (`prompt | llm`).

### Two Main Types in LangChain
1. **`PromptTemplate`** – For simple, single-string prompts.
2. **`ChatPromptTemplate`** – For structured multi-role messages (`system`, `human`, `ai`). This is the standard choice for modern chat models like `ChatOllama`, `ChatGroq`, and `ChatOpenAI`.

### Example: `ChatPromptTemplate` in Python

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from studybuddy.llm import get_llm

# Initialize your model --> llm = ChatGroq(model="openai/gpt-oss-120b")
llm = get_llm()

# Define the template with {placeholders}
# def explain_chain(level, topic):
explain = ChatPromptTemplate.from_messages([
    ("system", "You explain topics to a {level} learner in under 120 words."),
    ("human", "Explain {topic}."),
])
    
# Combine them using LCEL (pipe operator)
explain_chain = explain | llm | StrOutputParser()

# 4. Invoke the chain with dynamic values
print(explain_chain.invoke({"level": "school", "topic": "embeddings"}))

```

### What Really Happens Behind the Scene:
When `.invoke()` runs, `ChatPromptTemplate` fills in `{level}` and `{topic}` and produces a structured list of message objects before sending them to the LLM:

```text
SystemMessage(content="You explain topics to a  school learner in under 120 words.")
HumanMessage(content="Explain emmbeddings.")
```

To reuse the exact same chain for a different topic or audience, you only change the dictionary passed to `.invoke()`—the prompt structure stays untouched.

### Output:
``` text
Embeddings** are a way for computers to turn words, pictures, or other data into lists of numbers that capture their meaning.  

- **Why numbers?**  Machines understand math, not language, so we translate each item into a “vector” (a short list of numbers).  
- **How it works:**  A model looks at lots of examples (e.g., sentences) and learns to assign similar numbers to things that appear in similar contexts.  
- **Result:**  Words like *cat* and *kitten* end up with vectors that are close together, while *cat* and *car* are far apart.  
- **Uses:**  Search engines, translation, chatbots, and image‑recognition all rely on embeddings to compare and reason about data.  

In short, embeddings are numeric “fingerprints” that let computers compare meanings.
```
---

## 2. AI Workflows vs. AI Agents

The core difference between an **AI Workflow** and an **AI Agent** comes down to **who controls the next step**: your code, or the LLM.

- **AI Workflow:** A system where LLMs and tools are orchestrated through **predefined code paths**. You script the exact sequence of steps upfront, and the LLM handles the intelligence inside each step.
- **AI Agent:** A system where the **LLM dynamically directs its own processes and tool usage**, deciding what to do next in a loop until the goal is achieved.

### AI Workflows (Structured & Predictable)
In an AI workflow, the developer defines the flowchart before the system ever runs. Every execution follows explicit, deterministic paths, making workflows easy to test, debug, and budget for.

**Common Workflow Patterns:**
- **Prompt Chaining:** Breaking a task into fixed sequential steps where each LLM call processes the output of the previous one (e.g., draft an outline → write the article → translate it).
- **Routing:** Classifying an incoming request and sending it down a specialized branch (e.g., billing questions to one prompt, technical bugs to another).
- **Parallelization:** Running multiple LLM calls at the same time—either splitting a task into independent subtasks (*sectioning*) or running the same prompt multiple times to compare outputs (*voting*).
- **Evaluator–Optimizer:** One LLM generates a response and a second LLM critiques it in a bounded loop until it meets a quality bar.

### AI Agents (Autonomous & Adaptive)
Instead of following a fixed script, an AI agent is given a **goal**, **memory**, and a **set of tools** (like web search, database queries, or code execution). It operates in an autonomous loop:

1. **Reason & Plan:** Analyze the user's goal and decide the next action.
2. **Act:** Call a tool or generate an intermediate result.
3. **Observe & Adapt:** Inspect the tool's output, self-correct if something failed, and decide whether to take another step or return the final answer.

Because the agent chooses its own path at runtime, it can handle open-ended, unpredictable problems like coding assistants, deep research, or complex customer support.

### Side-by-Side Comparison

| Dimension | AI Workflow | AI Agent |
| :--- | :--- | :--- |
| **Control Flow** | Predefined by developer code | Decided dynamically by the LLM |
| **Predictability** | High (deterministic paths) | Lower (varies by runtime discoveries) |
| **Flexibility** | Rigid—best for repeatable tasks | High—adapts to ambiguity and errors |
| **Cost & Latency** | Predictable (fixed number of LLM calls) | Variable (loops can consume more tokens) |
| **Debugging** | Straightforward (isolated steps) | Harder (requires tracing & guardrails) |
| **Best Analogy** | Following a fixed recipe | A chef improvising a meal from available ingredients |


