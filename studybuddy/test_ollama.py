# 1. Install Ollama, then in a terminal:  ollama pull llama3.2
# 2. pip install langchain-ollama
import time
from langchain_ollama import ChatOllama
from studybuddy.llm import get_llm, get_llm2

#get_llm()--> model="openai/gpt-oss-120b"
#get_llm2()--> model="openai/gpt-oss-20b"

models = {"groq_large_model": get_llm(), "groq_small_model":get_llm2() ,"local": ChatOllama(model="llama3.2")}
for name, model in models.items():
    start = time.time()
    answer = model.invoke("What is generative AI? Answer in one line.").content
    print(f"{name}: {time.time() - start:.1f}s -> {answer}")