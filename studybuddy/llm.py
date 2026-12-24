from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()  # reads GROQ_API_KEY from .env

def get_llm():
    # Pick a current model from console.groq.com/docs/models
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.3)

    # reply = llm.invoke([
    #     ("system", "You are a patient teacher for absolute beginners."),
    #     ("human", "Give short breif about langchain."),
    # ])
    # return(reply.content)
    return llm

def get_llm2():
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.3)
    return llm