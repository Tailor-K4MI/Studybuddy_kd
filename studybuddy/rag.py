from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from studybuddy.llm import get_llm
from studybuddy.kb import get_retriever


def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata.get('source')} p.{d.metadata.get('page', '-')}]\n{d.page_content}"
        for d in docs
    )
if __name__ == "__main__":
    retriever = get_retriever()

    rag_prompt = ChatPromptTemplate.from_messages([
        ("system",
        "Answer only from the context below. If the answer is not in it, "
        "say \"I don't know from these notes.\" End with the sources you used.\n\n"
        "Context:\n{context}"),
        ("human", "{question}"),
    ])

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | rag_prompt | get_llm() | StrOutputParser()
    )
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
    
