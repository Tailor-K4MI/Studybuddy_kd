# Day 02: Langchain

![AI Agent Basics](<images/LangChain.png>)

**LangChain – a quick beginner‑friendly overview**

| What it is | Why it matters | Core ideas | Typical uses |
|------------|----------------|------------|--------------|
| **A Python (and now JavaScript/TS) library** that helps you build applications powered by large language models (LLMs) such as OpenAI’s GPT, Anthropic’s Claude, etc. | It takes care of the “glue” work—connecting LLMs to other tools, data sources, and logic—so you can focus on the actual product or feature you want. | 1️⃣ **Chains** – sequences of steps (prompt → LLM → post‑processing). <br>2️⃣ **Agents** – LLMs that can decide which tool to call next (search, calculator, database, etc.). <br>3️⃣ **Memory** – a way to store conversation history or other context across calls. <br>4️⃣ **Data loaders / retrievers** – fetch relevant text from files, APIs, vector stores, etc., before sending a prompt. | • Chatbots that remember past messages <br>• Q&A over private documents (PDFs, docs, code) <br>• Automated report generation <br>• Decision‑making assistants that can browse the web or run code |

### How it works (in plain language)

1. **You write a prompt** (the text you send to the LLM).  
2. **LangChain builds a “chain”** – maybe:  
   - *Load relevant documents* → *Summarize them* → *Ask the LLM a question using that summary* → *Post‑process the answer*.  
3. **If the task needs extra tools**, you can turn the LLM into an **agent** that says “I need to look up the latest stock price → call a finance API → use the result in the next prompt**.  
4. **Memory** lets the system keep track of earlier interactions, so the conversation feels continuous.  

### Minimal example (Python)

```python
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# 1️⃣ Choose an LLM (you need an API key for OpenAI)
llm = OpenAI(model="gpt-4o-mini")

# 2️⃣ Define a simple prompt template
prompt = PromptTemplate(
    input_variables=["topic"],
    template="Write a short, friendly explanation of {topic} for a beginner."
)

# 3️⃣ Build the chain (prompt → LLM)
chain = LLMChain(llm=llm, prompt=prompt)

# 4️⃣ Run it
print(chain.run({"topic": "photosynthesis"}))
```

*What happens?*  
- LangChain fills the `{topic}` placeholder.  
- Sends the full prompt to the LLM.  
- Returns the LLM’s answer, ready to display.

### When to reach for LangChain

- **You need more than a single LLM call** (e.g., retrieve docs, do calculations, call APIs).  
- **You want the app to remember past interactions** without writing your own state‑management code.  
- **You’d like a modular, reusable structure** so you can swap out prompts, models, or data sources later.

### TL;DR

LangChain is a helper library that makes it easy to stitch together language‑model calls, external tools, and memory into coherent “chains” or “agents.” It lets beginners (and experts) build smarter LLM‑powered apps without reinventing the plumbing each time.